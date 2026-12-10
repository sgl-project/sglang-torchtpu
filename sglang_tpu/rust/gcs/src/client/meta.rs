//! Object metadata cache.

use super::*;

pub(super) const MAX_META_CACHE_ENTRIES: usize = 16_384;

#[derive(Clone, Debug)]
pub struct CachedObjEntry {
    pub exists: bool,
    pub size: u64,
    pub cached_at_ms: u64,
}

impl GcsClientInner {
    pub(super) fn cache_metadata(&self, key: String, entry: CachedObjEntry) {
        // Serialize admission/rotation, never network work. Call without a map
        // guard: rotation locks every shard. Removals can only reduce cardinality.
        let mut epoch_ms = self.meta_cache_epoch_ms.lock().unwrap();
        let now_ms = now_epoch_ms();
        let aged = now_ms.saturating_sub(*epoch_ms) >= self.meta_cache_ttl_ms;
        let full =
            self.meta_cache.len() >= MAX_META_CACHE_ENTRIES && !self.meta_cache.contains_key(&key);
        if aged || full {
            // Metadata is only a hint, so clear the whole map instead of scanning it on
            // every insert at capacity.
            self.meta_cache.clear();
            *epoch_ms = now_ms;
        }
        self.meta_cache.insert(key, entry);
    }
}
