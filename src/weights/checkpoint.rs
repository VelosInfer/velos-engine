//! Reading a checkpoint: safetensors files, either one `model.safetensors` or
//! shards listed by `model.safetensors.index.json`.
//!
//! safetensors layout: a `u64` little-endian header length, a JSON header
//! mapping each tensor name to `{dtype, shape, data_offsets: [start, end]}`
//! (offsets relative to the end of the header), then the raw bytes, row-major.
//!
//! Each shard is **memory-mapped** when one of its tensors is first asked for,
//! and [`Checkpoint::view`] hands out the tensor's bytes in place: nothing is
//! copied, and only the pages a caller touches are read from disk — a rank
//! that takes the second half of a row-split tensor never reads the first. A
//! shard the index lists but that was never downloaded only fails when
//! something in it is needed. The files must not change while mapped (a
//! truncated file faults on access); checkpoints are read-only here.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use hal_api::dtype::DType;

use super::{WeightError, WeightResult};
use crate::tensor_mem::dtype_bytes;

const INDEX_FILE: &str = "model.safetensors.index.json";
const SINGLE_FILE: &str = "model.safetensors";
/// Guards against a corrupt length claiming most of the file as header.
const MAX_HEADER: usize = 256 << 20;

/// A tensor's name, element type and extents — everything but its bytes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TensorMeta {
    pub name: String,
    #[serde(with = "dtype_name")]
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorMeta {
    /// Bytes of the tensor's data.
    pub fn nbytes(&self) -> usize {
        self.shape.iter().product::<usize>() * dtype_bytes(self.dtype)
    }
}

/// A tensor in host memory, row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor {
    pub meta: TensorMeta,
    pub data: Vec<u8>,
}

impl HostTensor {
    /// Checks that `data` holds exactly `meta.shape` x `meta.dtype`.
    pub fn validate(&self) -> WeightResult<()> {
        let want = self.meta.nbytes();
        if self.data.len() == want {
            Ok(())
        } else {
            let m = &self.meta;
            Err(WeightError(format!(
                "tensor `{}`: {} bytes for shape {:?} {:?}, expected {want}",
                m.name,
                self.data.len(),
                m.shape,
                m.dtype
            )))
        }
    }
}

/// A checkpoint tensor in place: its meta and its bytes in the mapped file.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub meta: &'a TensorMeta,
    pub data: &'a [u8],
}

/// A read-only mapping of a whole file.
struct Mapping {
    ptr: *mut std::ffi::c_void,
    len: usize,
}

// SAFETY: the mapping is read-only and owned; sharing `&[u8]` views of it
// across threads is as safe as sharing any immutable byte slice.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    fn map(file: &File, len: usize) -> std::io::Result<Self> {
        use rustix::mm::{mmap, MapFlags, ProtFlags};
        // SAFETY: a fresh private read-only mapping of `len` bytes of `file`;
        // nothing else aliases it as mutable.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, ProtFlags::READ, MapFlags::PRIVATE, file, 0)? };
        Ok(Self { ptr, len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes for as long as `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what `map` mapped; no view outlives `self`.
        let _ = unsafe { rustix::mm::munmap(self.ptr, self.len) };
    }
}

/// One mapped, parsed shard file.
struct Shard {
    map: Mapping,
    /// Tensor name -> (meta, byte range in `map`).
    tensors: HashMap<String, (TensorMeta, std::ops::Range<usize>)>,
}

/// An opened model directory. Shareable across threads (one per rank); each
/// shard is mapped once, on first use.
pub struct Checkpoint {
    dir: PathBuf,
    /// Tensor name -> shard file name (relative to `dir`).
    file_of: HashMap<String, String>,
    /// Shard file name -> the shard, mapped on first use (or why it could not be).
    shards: HashMap<String, OnceLock<Result<Shard, WeightError>>>,
}

impl Checkpoint {
    /// Opens `dir`: its index if present, else its single `model.safetensors`.
    pub fn open(dir: &Path) -> WeightResult<Self> {
        let (index, single) = (dir.join(INDEX_FILE), dir.join(SINGLE_FILE));
        let (file_of, shards) = if index.exists() {
            let file_of = read_index(&index)?;
            let shards = file_of.values().map(|f| (f.clone(), OnceLock::new())).collect();
            (file_of, shards)
        } else if single.exists() {
            let shard = Shard::open(&single)?;
            let file_of = shard.tensors.keys().map(|n| (n.clone(), SINGLE_FILE.to_string())).collect();
            (file_of, HashMap::from([(SINGLE_FILE.to_string(), OnceLock::from(Ok(shard)))]))
        } else {
            return Err(WeightError(format!("{}: neither {INDEX_FILE} nor {SINGLE_FILE} found", dir.display())));
        };
        Ok(Self { dir: dir.to_path_buf(), file_of, shards })
    }

    /// Whether the checkpoint holds `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.file_of.contains_key(name)
    }

    /// `name`'s dtype and shape, from the header alone.
    pub fn meta(&self, name: &str) -> WeightResult<TensorMeta> {
        Ok(self.view(name)?.meta.clone())
    }

    /// `name` in place, without copying or reading its data yet.
    pub fn view(&self, name: &str) -> WeightResult<TensorView<'_>> {
        let file = self
            .file_of
            .get(name)
            .ok_or_else(|| WeightError(format!("no tensor `{name}` in {}", self.dir.display())))?;
        let shard = self.shards[file].get_or_init(|| Shard::open(&self.dir.join(file))).as_ref().map_err(Clone::clone)?;
        let (meta, range) = shard.tensors.get(name).ok_or_else(|| {
            WeightError(format!("the index places `{name}` in `{file}`, but that file does not hold it"))
        })?;
        Ok(TensorView { meta, data: &shard.map.bytes()[range.clone()] })
    }

    /// Reads `name` whole into host memory (a copy of [`view`](Self::view)).
    pub fn read(&self, name: &str) -> WeightResult<HostTensor> {
        let v = self.view(name)?;
        Ok(HostTensor { meta: v.meta.clone(), data: v.data.to_vec() })
    }
}

/// `weight_map` of an index file: tensor name -> shard file name.
fn read_index(path: &Path) -> WeightResult<HashMap<String, String>> {
    let bad = |why: String| WeightError(format!("{}: {why}", path.display()));
    let text = std::fs::read_to_string(path).map_err(|e| bad(e.to_string()))?;
    let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(format!("not JSON: {e}")))?;
    json.get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| bad("no `weight_map` object".into()))?
        .iter()
        .map(|(name, file)| {
            file.as_str()
                .map(|f| (name.clone(), f.to_string()))
                .ok_or_else(|| bad(format!("`{name}` maps to a non-string")))
        })
        .collect()
}

/// safetensors dtype name -> [`DType`].
fn dtype_from_name(name: &str) -> Option<DType> {
    Some(match name {
        "F64" => DType::F64,
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::Bf16,
        "F8_E4M3" => DType::F8E4M3,
        "F8_E5M2" => DType::F8E5M2,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "I8" => DType::I8,
        "U64" => DType::U64,
        "U32" => DType::U32,
        "U16" => DType::U16,
        "U8" => DType::U8,
        "BOOL" => DType::Bool,
        _ => return None,
    })
}

/// The safetensors dtype string for `d`, or `None` for a dtype this crate
/// never stores. The inverse of [`dtype_from_name`].
fn dtype_to_name(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::F64 => "F64",
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E5M2 => "F8_E5M2",
        DType::I64 => "I64",
        DType::I32 => "I32",
        DType::I16 => "I16",
        DType::I8 => "I8",
        DType::U64 => "U64",
        DType::U32 => "U32",
        DType::U16 => "U16",
        DType::U8 => "U8",
        DType::Bool => "BOOL",
        _ => return None,
    })
}

/// `#[serde(with = "dtype_name")]`: a [`DType`] as its safetensors string, so
/// a [`TensorMeta`] round-trips through the manifest by the same names the
/// checkpoint header uses.
pub(crate) mod dtype_name {
    use super::{dtype_from_name, dtype_to_name, DType};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(d: &DType, s: S) -> Result<S::Ok, S::Error> {
        let name = dtype_to_name(*d).ok_or_else(|| serde::ser::Error::custom(format!("dtype {d:?} is not storable")))?;
        s.serialize_str(name)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<DType, D::Error> {
        let s = String::deserialize(d)?;
        dtype_from_name(&s).ok_or_else(|| serde::de::Error::custom(format!("unknown dtype `{s}`")))
    }
}

impl Shard {
    /// Maps `path` and parses its header, checking every tensor's byte range
    /// against its shape and dtype and against the file's length.
    fn open(path: &Path) -> WeightResult<Self> {
        let bad = |why: String| WeightError(format!("{}: {why}", path.display()));
        let file = File::open(path).map_err(|e| bad(e.to_string()))?;
        let file_len = file.metadata().map_err(|e| bad(e.to_string()))?.len() as usize;
        if file_len < 8 {
            return Err(bad(format!("{file_len} bytes is too short for a safetensors file")));
        }
        // The mapping outlives `file`: closing the descriptor keeps it valid.
        let map = Mapping::map(&file, file_len).map_err(|e| bad(format!("mapping: {e}")))?;
        let bytes = map.bytes();

        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if header_len > MAX_HEADER || 8 + header_len > file_len {
            return Err(bad(format!("header length {header_len} does not fit a {file_len}-byte file")));
        }
        let json: serde_json::Value =
            serde_json::from_slice(&bytes[8..8 + header_len]).map_err(|e| bad(format!("header is not JSON: {e}")))?;
        let entries = json.as_object().ok_or_else(|| bad("header is not a JSON object".into()))?;

        let data_start = 8 + header_len;
        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, v) in entries {
            if name == "__metadata__" {
                continue;
            }
            let field = |k: &str| v.get(k).ok_or_else(|| bad(format!("tensor `{name}` has no `{k}`")));
            let dtype_name = field("dtype")?.as_str().unwrap_or_default();
            let dtype = dtype_from_name(dtype_name)
                .ok_or_else(|| bad(format!("tensor `{name}`: unsupported dtype `{dtype_name}`")))?;
            let shape = field("shape")?
                .as_array()
                .and_then(|a| a.iter().map(|d| d.as_u64().map(|d| d as usize)).collect::<Option<Vec<_>>>())
                .ok_or_else(|| bad(format!("tensor `{name}`: bad shape")))?;
            let (start, end) = field("data_offsets")?
                .as_array()
                .and_then(|a| Some((a.first()?.as_u64()? as usize, a.get(1)?.as_u64()? as usize)))
                .ok_or_else(|| bad(format!("tensor `{name}`: bad data_offsets")))?;
            let meta = TensorMeta { name: name.clone(), dtype, shape };
            if end < start || end - start != meta.nbytes() || data_start + end > file_len {
                return Err(bad(format!(
                    "tensor `{name}`: offsets {start}..{end} do not match {:?} {:?}",
                    meta.shape, meta.dtype
                )));
            }
            tensors.insert(name.clone(), (meta, data_start + start..data_start + end));
        }
        Ok(Self { map, tensors })
    }
}

/// Test helper: writes a safetensors file holding `tensors`.
#[cfg(test)]
pub(crate) fn write_safetensors(path: &Path, tensors: &[HostTensor]) {
    use std::io::Write;

    let name_of = |d: DType| dtype_to_name(d).unwrap_or_else(|| panic!("test writer: unsupported {d:?}"));
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for t in tensors {
        let m = &t.meta;
        header.insert(
            m.name.clone(),
            serde_json::json!({"dtype": name_of(m.dtype), "shape": m.shape, "data_offsets": [offset, offset + t.data.len()]}),
        );
        offset += t.data.len();
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = File::create(path).unwrap();
    out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    out.write_all(&header).unwrap();
    for t in tensors {
        out.write_all(&t.data).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("velos-ckpt-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn u8s(name: &str, shape: &[usize], data: &[u8]) -> HostTensor {
        HostTensor { meta: TensorMeta { name: name.into(), dtype: DType::U8, shape: shape.to_vec() }, data: data.to_vec() }
    }

    #[test]
    fn reads_a_single_model_safetensors() {
        let dir = temp_dir("single");
        let (a, b) = (u8s("a", &[2, 3], &[1, 2, 3, 4, 5, 6]), u8s("b", &[2], &[9, 8]));
        write_safetensors(&dir.join(SINGLE_FILE), &[a.clone(), b.clone()]);

        let ckpt = Checkpoint::open(&dir).unwrap();
        assert!(ckpt.contains("a") && ckpt.contains("b") && !ckpt.contains("c"));
        assert_eq!(ckpt.meta("a").unwrap(), a.meta);
        assert_eq!(ckpt.read("b").unwrap(), b, "second tensor: offsets past the first");
        assert_eq!(ckpt.read("a").unwrap(), a);
        assert!(ckpt.read("c").unwrap_err().0.contains("no tensor `c`"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn follows_the_index_and_tolerates_a_missing_shard_until_it_is_needed() {
        let dir = temp_dir("index");
        write_safetensors(&dir.join("s1.safetensors"), &[u8s("x", &[1], &[7])]);
        let index = serde_json::json!({"weight_map": {"x": "s1.safetensors", "y": "s2.safetensors", "z": "s1.safetensors"}});
        std::fs::write(dir.join(INDEX_FILE), index.to_string()).unwrap();

        let ckpt = Checkpoint::open(&dir).unwrap();
        assert_eq!(ckpt.read("x").unwrap().data, [7]);
        assert!(ckpt.contains("y"), "listed by the index");
        assert!(ckpt.meta("y").unwrap_err().0.contains("s2.safetensors"), "its shard is not on disk");
        assert!(ckpt.read("z").unwrap_err().0.contains("does not hold it"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_corrupt_files_and_empty_directories() {
        let dir = temp_dir("bad");
        assert!(Checkpoint::open(&dir).err().unwrap().0.contains("neither"));

        // Header length beyond the file.
        std::fs::write(dir.join(SINGLE_FILE), 1000u64.to_le_bytes()).unwrap();
        assert!(Checkpoint::open(&dir).err().unwrap().0.contains("does not fit"));

        // Offsets that disagree with shape x dtype.
        let header = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,3]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0; 3]);
        std::fs::write(dir.join(SINGLE_FILE), &bytes).unwrap();
        assert!(Checkpoint::open(&dir).err().unwrap().0.contains("do not match"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The downloaded first four layers (git-ignored; skipped when absent).
    #[test]
    fn reads_the_real_four_layer_checkpoint() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
        if !dir.exists() {
            eprintln!("{} not generated; skipping", dir.display());
            return;
        }
        let ckpt = Checkpoint::open(&dir).unwrap();
        let p = "model.language_model.layers.3.self_attn.";
        let q = ckpt.meta(&format!("{p}q_proj.weight")).unwrap();
        assert_eq!((q.dtype, q.shape), (DType::F8E4M3, vec![8192, 2048]));
        let s = ckpt.read(&format!("{p}o_proj.weight_scale_inv")).unwrap();
        assert_eq!((s.meta.dtype, s.meta.shape.clone()), (DType::Bf16, vec![16, 32]));
        s.validate().unwrap();
        let conv = ckpt.meta("model.language_model.layers.0.linear_attn.conv1d.weight").unwrap();
        assert_eq!(conv.shape, vec![8192, 1, 4]);
        let embed = ckpt.meta("model.language_model.embed_tokens.weight").unwrap();
        assert_eq!((embed.dtype, embed.shape), (DType::Bf16, vec![248320, 2048]));
    }
}
