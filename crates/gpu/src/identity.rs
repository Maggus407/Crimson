//! Stable physical adapter and driver identity. Never use a Vulkan ordinal for persistence.
use super::*;

impl Gpu {
    /// Opaque material for the caller's private compatibility key. No UUID in diagnostics.
    pub fn cache_identity(&self) -> Option<Vec<u8>> {
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut ids)
            .push_next(&mut driver);
        // SAFETY: this live physical device belongs to this instance. The two
        // extension structures and their output chain live until the call returns.
        unsafe {
            self.instance
                .get_physical_device_properties2(self.pdev, &mut props)
        };
        let p = props.properties;
        if ids.device_uuid == [0; 16] {
            return None;
        }
        let mut out = ids.device_uuid.to_vec();
        out.extend(ids.driver_uuid);
        out.extend(p.pipeline_cache_uuid);
        for n in [
            p.vendor_id,
            p.device_id,
            p.api_version,
            p.driver_version,
            driver.driver_id.as_raw() as u32,
        ] {
            out.extend(n.to_le_bytes());
        }
        Some(out)
    }
}
