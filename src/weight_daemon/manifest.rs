//! One rank's manifest: what an engine needs to map and address the slab the
//! daemon loaded for it. One JSON file per rank, named by its placement.

use std::path::{Path, PathBuf};

use hal_api::device::DeviceId;
use hal_api::memory::IpcMemHandle;
use rustix::process::{getpid, test_kill_process, Pid};
use serde::{Deserialize, Serialize};

use crate::weights::components::Placement;
use crate::weights::{TensorMeta, WeightError, WeightResult};

/// Where one resident tensor lives in the slab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub meta: TensorMeta,
    /// Byte offset from the slab's base.
    pub offset: usize,
}

/// One rank's published slab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// The family it was loaded for (`config.json`'s `model_type`).
    pub model_type: String,
    /// The rank it was loaded for (including the parallel degrees).
    pub at: Placement,
    /// The device the slab is on; an engine must map it on the same one.
    #[serde(with = "device_id")]
    pub device: DeviceId,
    /// The daemon's process id: a manifest whose daemon is gone is stale.
    pub daemon_pid: u32,
    /// The slab's size — the handle does not record it.
    pub slab_bytes: usize,
    /// The slab's IPC handle (hex in the file).
    #[serde(with = "ipc_handle")]
    pub ipc_handle: IpcMemHandle,
    /// Every resident tensor, in load order.
    pub tensors: Vec<ManifestEntry>,
}

impl Manifest {
    /// `rank-tp{tp_rank}-ep{ep_rank}.json`.
    pub fn file_name(at: &Placement) -> String {
        format!("rank-tp{}-ep{}.json", at.tp_rank, at.ep_rank)
    }

    /// `dir`'s manifest file for `at`.
    pub fn path(dir: &Path, at: &Placement) -> PathBuf {
        dir.join(Self::file_name(at))
    }

    /// This manifest as pretty JSON — the one place it is serialized.
    pub fn to_json(&self) -> WeightResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| WeightError(format!("manifest serialize: {e}")))
    }

    /// Parses a manifest from JSON — the inverse of [`to_json`](Self::to_json).
    pub fn from_json(text: &str) -> WeightResult<Self> {
        serde_json::from_str(text).map_err(|e| WeightError(format!("manifest parse: {e}")))
    }

    /// Writes `self` to [`path`](Self::path) atomically: a temporary file in
    /// `dir`, then a rename, so a reader sees it whole or not at all.
    pub fn write(&self, dir: &Path) -> WeightResult<()> {
        let final_path = Self::path(dir, &self.at);
        // The daemon's pid keeps concurrent ranks' temp files distinct.
        let tmp = dir.join(format!(".{}.{}.tmp", Self::file_name(&self.at), self.daemon_pid));
        std::fs::write(&tmp, self.to_json()?).map_err(|e| WeightError(format!("{}: {e}", tmp.display())))?;
        std::fs::rename(&tmp, &final_path).map_err(|e| WeightError(format!("{}: {e}", final_path.display())))
    }

    /// Reads `at`'s manifest from `dir`. An error if it is missing or
    /// malformed.
    pub fn read(dir: &Path, at: &Placement) -> WeightResult<Self> {
        let path = Self::path(dir, at);
        let text = std::fs::read_to_string(&path).map_err(|e| WeightError(format!("{}: {e}", path.display())))?;
        Self::from_json(&text)
    }

    /// Refuses a manifest that is not for this engine: another model type,
    /// placement or device, or a daemon that is no longer running.
    pub fn check(&self, model_type: &str, at: &Placement, device: DeviceId) -> WeightResult<()> {
        if self.model_type != model_type {
            return Err(WeightError(format!("manifest is for model `{}`, this engine is `{model_type}`", self.model_type)));
        }
        if &self.at != at {
            return Err(WeightError(format!("manifest is for {:?}, this engine is {at:?}", self.at)));
        }
        if self.device != device {
            return Err(WeightError(format!("manifest is for device {:?}, this engine is on {device:?}", self.device)));
        }
        let pid = Pid::from_raw(self.daemon_pid as i32).ok_or_else(|| WeightError(format!("bad daemon pid {}", self.daemon_pid)))?;
        // `kill(pid, 0)`: no signal sent, just a liveness/permission probe.
        test_kill_process(pid).map_err(|e| WeightError(format!("daemon pid {} is not running: {e}", self.daemon_pid)))?;
        Ok(())
    }

    /// This process's pid, for a manifest the daemon is about to publish.
    pub fn current_pid() -> u32 {
        getpid().as_raw_pid() as u32
    }
}

/// `#[serde(with = "device_id")]`: a [`DeviceId`] as `{kind, index}`, with the
/// kind a lowercase string. [`DeviceKind`](hal_api::device::DeviceKind) is a
/// foreign non-exhaustive enum, so it cannot derive serde itself.
mod device_id {
    use hal_api::device::{DeviceId, DeviceKind};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Repr {
        kind: String,
        index: u32,
    }

    fn kind_to_str(kind: DeviceKind) -> String {
        match kind {
            DeviceKind::Cpu => "cpu".into(),
            DeviceKind::Cuda => "cuda".into(),
            DeviceKind::Rocm => "rocm".into(),
            DeviceKind::Metal => "metal".into(),
            DeviceKind::Xpu => "xpu".into(),
            DeviceKind::Ascend => "ascend".into(),
            DeviceKind::Other(n) => format!("other:{n}"),
            _ => "unknown".into(),
        }
    }

    fn kind_from_str(s: &str) -> Option<DeviceKind> {
        Some(match s {
            "cpu" => DeviceKind::Cpu,
            "cuda" => DeviceKind::Cuda,
            "rocm" => DeviceKind::Rocm,
            "metal" => DeviceKind::Metal,
            "xpu" => DeviceKind::Xpu,
            "ascend" => DeviceKind::Ascend,
            other => DeviceKind::Other(other.strip_prefix("other:")?.parse().ok()?),
        })
    }

    pub fn serialize<S: Serializer>(id: &DeviceId, s: S) -> Result<S::Ok, S::Error> {
        Repr { kind: kind_to_str(id.kind), index: id.index }.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<DeviceId, D::Error> {
        let r = Repr::deserialize(d)?;
        let kind = kind_from_str(&r.kind).ok_or_else(|| serde::de::Error::custom(format!("unknown device kind `{}`", r.kind)))?;
        Ok(DeviceId { kind, index: r.index })
    }
}

/// `#[serde(with = "ipc_handle")]`: the opaque handle bytes as a hex string.
mod ipc_handle {
    use hal_api::memory::IpcMemHandle;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(h: &IpcMemHandle, s: S) -> Result<S::Ok, S::Error> {
        let mut hex = String::with_capacity(h.0.len() * 2);
        for b in &h.0 {
            hex.push_str(&format!("{b:02x}"));
        }
        s.serialize_str(&hex)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<IpcMemHandle, D::Error> {
        let hex = String::deserialize(d)?;
        if hex.len() % 2 != 0 {
            return Err(serde::de::Error::custom("odd-length hex handle"));
        }
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
            .collect::<Result<Vec<u8>, _>>()
            .map_err(|e| serde::de::Error::custom(format!("bad hex handle: {e}")))?;
        Ok(IpcMemHandle(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::ParallelSpec;

    fn sample() -> Manifest {
        Manifest {
            model_type: "qwen3_5_moe".into(),
            at: Placement { spec: ParallelSpec { tp: 2, ep: 1 }, tp_rank: 1, ep_rank: 0 },
            device: DeviceId { kind: hal_api::device::DeviceKind::Cuda, index: 1 },
            daemon_pid: 4321,
            slab_bytes: 1 << 20,
            ipc_handle: IpcMemHandle(vec![0xde, 0xad, 0xbe, 0xef, 0x00, 0x7f]),
            tensors: vec![
                ManifestEntry {
                    meta: TensorMeta { name: "embed_tokens.weight".into(), dtype: hal_api::dtype::DType::Bf16, shape: vec![64, 2048] },
                    offset: 0,
                },
                ManifestEntry {
                    meta: TensorMeta { name: "layers.0.qkv.weight".into(), dtype: hal_api::dtype::DType::F8E4M3, shape: vec![2560, 2048] },
                    offset: 262_144,
                },
            ],
        }
    }

    #[test]
    fn manifest_round_trips_through_json() {
        let m = sample();
        let back = Manifest::from_json(&m.to_json().unwrap()).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn the_json_is_human_readable() {
        let json = sample().to_json().unwrap();
        // dtype by its safetensors name, handle as hex, device kind as a string.
        assert!(json.contains("\"F8_E4M3\""), "{json}");
        assert!(json.contains("deadbeef007f"), "{json}");
        assert!(json.contains("\"cuda\""), "{json}");
    }
}

