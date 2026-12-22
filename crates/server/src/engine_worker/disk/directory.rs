//! All operations are relative to a pinned directory descriptor. Never chmod, truncate,
//! follow links, or replace a pre-existing path. This cache is for a trusted local user.
use super::*;
use rustix::fs::{self, AtFlags, Mode, OFlags, RenameFlags};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path};

pub(super) struct Directory {
    dir: File,
    lock: File,
    path: PathBuf,
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) struct Id(u64, u64);

fn denied() -> io::Error {
    io::ErrorKind::PermissionDenied.into()
}

pub(super) fn identity(file: &File) -> io::Result<Id> {
    let m = file.metadata()?;
    if m.uid() != rustix::process::geteuid().as_raw()
        || !m.is_file()
        || m.nlink() != 1
        || m.mode() & 0o7777 != 0o600
    {
        return Err(denied());
    }
    Ok(Id(m.dev(), m.ino()))
}

fn enter(path: &Path, create: bool) -> io::Result<File> {
    if path.as_os_str().is_empty() {
        return Err(denied());
    }
    let mut at = File::open(if path.is_absolute() { "/" } else { "." })?;
    for part in path.components() {
        if matches!(part, Component::RootDir | Component::CurDir) {
            continue;
        }
        let name = part.as_os_str();
        let open = || {
            fs::openat(
                &at,
                name,
                OFlags::RDONLY | OFlags::CLOEXEC | OFlags::DIRECTORY | OFlags::NOFOLLOW,
                Mode::empty(),
            )
        };
        at = match open() {
            Err(rustix::io::Errno::NOENT) if create => {
                fs::mkdirat(&at, name, Mode::RWXU)?;
                open()?
            }
            other => other?,
        }
        .into();
    }
    let m = at.metadata()?;
    if m.uid() != rustix::process::geteuid().as_raw() || m.mode() & 0o7777 != 0o700 {
        return Err(denied());
    }
    Ok(at)
}

fn open_file(dir: &File, name: &str, flags: OFlags) -> io::Result<File> {
    let file = File::from(fs::openat(
        dir,
        name,
        flags | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK,
        if flags.contains(OFlags::CREATE) {
            Mode::RUSR | Mode::WUSR
        } else {
            Mode::empty()
        },
    )?);
    identity(&file)?;
    Ok(file)
}

const LOCK: &str = ".crimson-disk.lock";
const NEW: OFlags = OFlags::CREATE.union(OFlags::EXCL).union(OFlags::RDWR);

impl Directory {
    pub fn open(path: PathBuf) -> io::Result<Self> {
        let dir = enter(&path, true)?;
        let lock = match open_file(&dir, LOCK, NEW) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                open_file(&dir, LOCK, OFlags::RDWR)?
            }
            other => other?,
        };
        lock.try_lock().map_err(io::Error::other)?;
        let d = Self { dir, lock, path };
        d.validate()?;
        Ok(d)
    }
    fn validate(&self) -> io::Result<()> {
        let here = enter(&self.path, false)?.metadata()?;
        let opened = self.dir.metadata()?;
        if (here.dev(), here.ino()) != (opened.dev(), opened.ino())
            || identity(&self.lock)? != identity(&open_file(&self.dir, LOCK, OFlags::RDONLY)?)?
        {
            return Err(denied());
        }
        Ok(())
    }
    pub fn names(&self) -> io::Result<Vec<String>> {
        self.validate()?;
        let mut v = vec![];
        for entry in fs::Dir::read_from(&self.dir)? {
            if let Ok(name) = entry?.file_name().to_str()
                && name.starts_with("crimson-")
                && name.len() == 8 + 64 + 5
                && (name.ends_with(".conv") || name.ends_with(".part"))
            {
                v.push(name.to_owned());
            }
        }
        v.sort_unstable();
        Ok(v)
    }
    pub fn read(&self, name: &str) -> io::Result<File> {
        self.validate()?;
        open_file(&self.dir, name, OFlags::RDONLY)
    }
    pub fn remove(&self, name: &str, id: Id) -> io::Result<()> {
        if identity(&self.read(name)?)? != id {
            return Err(denied());
        }
        fs::unlinkat(&self.dir, name, AtFlags::empty())?;
        self.dir.sync_all()
    }
    pub fn create(&self, name: &str, size: u64) -> io::Result<Pending<'_>> {
        self.validate()?;
        let st = fs::fstatvfs(&self.dir)?;
        if st.f_bavail.saturating_mul(st.f_frsize) < size || (st.f_files > 0 && st.f_favail == 0) {
            return Err(io::ErrorKind::StorageFull.into());
        }
        let file = open_file(&self.dir, name, NEW)?;
        let id = identity(&file)?;
        Ok(Pending {
            file,
            id,
            dir: self,
            part: Some(name.into()),
        })
    }
}

/// A failed exclusive create never constructs this guard. Only the guard's inode is unlinked.
pub(super) struct Pending<'a> {
    pub file: File,
    id: Id,
    dir: &'a Directory,
    part: Option<String>,
}
impl Pending<'_> {
    pub fn publish(mut self, name: &str, expected: u64, used: SystemTime) -> io::Result<Id> {
        self.file.flush()?;
        self.file.set_modified(used)?;
        self.file.sync_all()?;
        let part = self.part.as_ref().unwrap();
        if self.file.metadata()?.len() != expected || identity(&self.dir.read(part)?)? != self.id {
            return Err(denied());
        }
        fs::renameat_with(
            &self.dir.dir,
            part.as_str(),
            &self.dir.dir,
            name,
            RenameFlags::NOREPLACE,
        )?;
        self.part = None;
        self.dir.dir.sync_all()?;
        Ok(self.id)
    }
}
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if let Some(name) = &self.part {
            let _ = self.dir.remove(name, self.id);
        }
    }
}
