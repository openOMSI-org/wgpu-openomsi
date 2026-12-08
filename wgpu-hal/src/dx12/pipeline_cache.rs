use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};
use parking_lot::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12PipelineState, D3D12_CACHED_PIPELINE_STATE, D3D12_SHADER_BYTECODE,
};

pub(super) const LIMIT: usize = 64 * 1024 * 1024;
const MAX_ENTRIES: usize = 4096;
const MAGIC: &[u8] = b"wgpu-dx12-cache-v2";
const ENTRY_HEADER: usize = 16;

fn checksum(key: &[u8], bytes: &[u8]) -> u64 {
    use core::hash::Hasher;
    let mut hash = std::hash::DefaultHasher::new();
    hash.write_usize(key.len());
    hash.write(key);
    hash.write(bytes);
    hash.finish()
}

pub(super) struct Key(Vec<u8>);

impl Key {
    pub(super) fn new(kind: &[u8]) -> Self {
        let mut key = Self(Vec::new());
        key.part(kind);
        key
    }

    pub(super) fn part(&mut self, bytes: &[u8]) {
        self.0
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.0.extend_from_slice(bytes);
    }

    pub(super) unsafe fn shader(&mut self, shader: D3D12_SHADER_BYTECODE) {
        let bytes = if shader.BytecodeLength == 0 {
            &[]
        } else {
            unsafe {
                core::slice::from_raw_parts(
                    shader.pShaderBytecode.cast::<u8>(),
                    shader.BytecodeLength,
                )
            }
        };
        self.part(bytes);
    }

    pub(super) fn finish(self) -> Vec<u8> {
        self.0
    }
}

#[derive(Debug, Default)]
struct Entries {
    map: BTreeMap<Vec<u8>, Arc<[u8]>>,
    bytes: usize,
}

impl Entries {
    fn remove(&mut self, key: &[u8]) {
        if let Some((key, blob)) = self.map.remove_entry(key) {
            self.bytes -= key.len() + blob.len() + ENTRY_HEADER;
        }
    }

    fn insert(&mut self, key: Vec<u8>, blob: Arc<[u8]>) {
        let Some(size) = key
            .len()
            .checked_add(blob.len())
            .and_then(|n| n.checked_add(ENTRY_HEADER))
        else {
            return;
        };
        if blob.is_empty() || size > LIMIT - MAGIC.len() {
            return;
        }
        self.remove(&key);
        while self.bytes + size > LIMIT - MAGIC.len() || self.map.len() >= MAX_ENTRIES {
            let Some((key, blob)) = self.map.pop_first() else {
                return;
            };
            self.bytes -= key.len() + blob.len() + ENTRY_HEADER;
        }
        self.bytes += size;
        self.map.insert(key, blob);
    }

    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() > LIMIT {
            return None;
        }
        let mut data = data.strip_prefix(MAGIC)?;
        let mut entries = Self::default();
        while !data.is_empty() {
            if entries.map.len() >= MAX_ENTRIES {
                return None;
            }
            let key_len = u32::from_le_bytes(data.get(..4)?.try_into().ok()?) as usize;
            let blob_len = u32::from_le_bytes(data.get(4..8)?.try_into().ok()?) as usize;
            let expected = u64::from_le_bytes(data.get(8..16)?.try_into().ok()?);
            data = data.get(ENTRY_HEADER..)?;
            let (key, rest) = data.split_at_checked(key_len)?;
            let (blob, rest) = rest.split_at_checked(blob_len)?;
            if key.is_empty()
                || blob.is_empty()
                || entries.map.contains_key(key)
                || checksum(key, blob) != expected
            {
                return None;
            }
            entries.insert(key.to_vec(), Arc::from(blob));
            data = rest;
        }
        Some(entries)
    }
}

#[derive(Debug)]
pub(super) struct Cache(Mutex<Entries>);

impl Cache {
    pub(super) fn new(data: Option<&[u8]>) -> Self {
        Self(Mutex::new(
            data.and_then(Entries::parse).unwrap_or_default(),
        ))
    }

    pub(super) fn get(&self, key: &[u8]) -> Option<Arc<[u8]>> {
        self.0.lock().map.get(key).cloned()
    }

    pub(super) fn insert(&self, key: Vec<u8>, blob: Arc<[u8]>) {
        self.0.lock().insert(key, blob);
    }

    pub(super) fn data(&self) -> Vec<u8> {
        let entries = self.0.lock();
        let mut data = Vec::with_capacity(MAGIC.len() + entries.bytes);
        data.extend_from_slice(MAGIC);
        for (key, blob) in &entries.map {
            data.extend_from_slice(&(key.len() as u32).to_le_bytes());
            data.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            data.extend_from_slice(&checksum(key, blob).to_le_bytes());
            data.extend_from_slice(key);
            data.extend_from_slice(blob);
        }
        data
    }
}

pub(super) fn create_pso(
    cache: Option<&Cache>,
    key: Option<Vec<u8>>,
    mut create: impl FnMut(D3D12_CACHED_PIPELINE_STATE) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let (Some(cache), Some(key)) = (cache, key) else {
        return create(Default::default());
    };
    let cached = cache.0.lock().map.get(&key).cloned();
    if let Some(blob) = cached {
        let result = create(D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: blob.as_ptr().cast(),
            CachedBlobSizeInBytes: blob.len(),
        });
        if result.is_ok() {
            return result;
        }
        cache.0.lock().remove(&key);
    }
    let pipeline = create(Default::default())?;
    if let Ok(blob) = unsafe { pipeline.GetCachedBlob() } {
        let len = unsafe { blob.GetBufferSize() };
        if len > 0 && len <= LIMIT {
            let bytes =
                unsafe { core::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), len) };
            cache.0.lock().insert(key, Arc::from(bytes));
        }
    }
    Ok(pipeline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let cache = Cache::new(None);
        cache
            .0
            .lock()
            .insert(b"shader A".to_vec(), Arc::from(&b"blob A"[..]));
        cache
            .0
            .lock()
            .insert(b"shader B".to_vec(), Arc::from(&b"blob B"[..]));
        let restored = Cache::new(Some(&cache.data()));
        assert_eq!(&*restored.0.lock().map[b"shader A".as_slice()], b"blob A");
        assert_eq!(restored.data(), cache.data());
    }

    #[test]
    fn rejects_truncated_data() {
        let cache = Cache::new(None);
        cache
            .0
            .lock()
            .insert(b"key".to_vec(), Arc::from(&b"blob"[..]));
        let data = cache.data();
        assert!(Cache::new(Some(&data[..data.len() - 1]))
            .0
            .lock()
            .map
            .is_empty());
    }

    #[test]
    fn rejects_corrupted_blob() {
        let cache = Cache::new(None);
        cache.insert(b"key".to_vec(), Arc::from(&b"blob"[..]));
        let mut data = cache.data();
        *data.last_mut().unwrap() ^= 1;
        assert!(Cache::new(Some(&data)).get(b"key").is_none());
    }

    #[test]
    fn distinct_keys_for_changed_parts() {
        let mut first = Key::new(b"render");
        first.part(b"ab");
        first.part(b"c");
        let mut second = Key::new(b"render");
        second.part(b"a");
        second.part(b"bc");
        assert_ne!(first.finish(), second.finish());
    }
}
