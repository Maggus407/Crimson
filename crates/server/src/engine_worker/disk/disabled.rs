//! No persistence unless descriptor-relative opens and publication are supported.
use super::{Options, run::Shop};
use crate::worker::{Failure, GenRequest, GenStats};
use engine::{decode::Decoder, spec::Session};
use serde_json::Value;

pub(crate) enum Disk {}

pub(crate) fn unsupported(_: &Options, _: bool) -> Option<&'static str> {
    Some("protected disk persistence is unavailable on this platform")
}
impl Disk {
    pub(crate) fn open(
        _: std::path::PathBuf,
        _: u64,
        _: &model::Weights,
        _: &Value,
    ) -> std::io::Result<Self> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
    pub(super) fn bind(
        &self,
        _: &Options,
        _: &gpu::Gpu,
        _: &engine::weights::DeviceWeights,
        _: &Decoder,
        t: Option<&crate::tower::Tower>,
    ) -> Value {
        let _ = t.and_then(|v| v.identity);
        match *self {}
    }
    pub(super) fn measured(&self, _: &mut GenStats) {
        match *self {}
    }
}
pub(super) fn restore(
    _: &mut Shop<'_, '_, '_>,
    _: &GenRequest,
    _: &[crate::tower::Rows],
) -> gpu::Result<Option<Value>> {
    Ok(None)
}
pub(super) fn save(d: &Disk, _: &mut Decoder, _: &mut Session) -> Result<(), Failure> {
    match *d {}
}
