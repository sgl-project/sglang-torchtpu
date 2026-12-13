//! Write a read into a caller-owned byte range or scatter one host page
//! across separate layer allocations in a page-major pool.

use std::sync::Arc;

use super::PageGroup;

// Integer checks cannot establish allocation ownership; callers must keep valid host
// buffers alive and prevent concurrent access for the duration of pointer I/O.
pub(super) fn validate_ptr_range(ptr: usize, size: usize) -> Result<(), String> {
    if size > 0 && (ptr == 0 || size > isize::MAX as usize || ptr.checked_add(size).is_none()) {
        return Err("Invalid pointer range".to_string());
    }
    Ok(())
}

/// Per-layer segments of a page-major host pool: page `p` of layer `l` is the
/// `sizes[l]` bytes at `bases[l] + p * sizes[l]`, and a page object is the layers'
/// blocks in layer order.
pub(super) struct HostPageLayout {
    bases: Vec<usize>,
    sizes: Vec<usize>,
    /// Offset of each layer's block inside the object.
    starts: Vec<usize>,
    num_blocks: usize,
    object_size: usize,
}

impl HostPageLayout {
    /// Check address arithmetic and collect allocation ranges for a batch-wide
    /// overlap check. The caller guarantees the allocations are live.
    fn new(
        bases: Vec<usize>,
        sizes: Vec<usize>,
        num_blocks: usize,
        spans: &mut Vec<(usize, usize)>,
    ) -> Result<Self, String> {
        let invalid = || "Invalid page layout".to_string();
        if bases.is_empty() || bases.len() != sizes.len() || num_blocks == 0 {
            return Err(invalid());
        }
        let mut starts = Vec::with_capacity(sizes.len());
        let mut object_size = 0usize;
        for (&base, &size) in bases.iter().zip(&sizes) {
            let span = size.checked_mul(num_blocks).ok_or_else(invalid)?;
            if size == 0 || validate_ptr_range(base, span).is_err() {
                return Err(invalid());
            }
            starts.push(object_size);
            object_size = object_size.checked_add(size).ok_or_else(invalid)?;
            spans.push((base, base + span));
        }
        Ok(Self {
            bases,
            sizes,
            starts,
            num_blocks,
            object_size,
        })
    }
}

/// Destination of one read. The owner of the memory guarantees it stays allocated and is
/// written by nobody else until the read future completes or is dropped.
#[derive(Clone)]
pub(super) enum ReadTarget {
    Ptr(usize),
    Page(Arc<HostPageLayout>, usize),
}

impl ReadTarget {
    /// Reject the whole batch before starting I/O if any destination overlaps.
    pub(super) fn pointers(
        ptrs: Vec<usize>,
        sizes: Vec<usize>,
        count: usize,
    ) -> Option<Vec<(Self, usize)>> {
        if ptrs.len() != count || sizes.len() != count {
            return None;
        }
        let mut spans = Vec::with_capacity(count);
        let mut reads = Vec::with_capacity(count);
        for (ptr, size) in ptrs.into_iter().zip(sizes) {
            validate_ptr_range(ptr, size).ok()?;
            if size != 0 {
                spans.push((ptr, ptr + size));
            }
            reads.push((Self::Ptr(ptr), size));
        }
        disjoint(spans).then_some(reads)
    }

    /// Validate every pool before any I/O. Page ids are local to a pool, but
    /// writable layer allocations must be disjoint across the entire batch.
    pub(super) fn pages(groups: Vec<PageGroup>, count: usize) -> Option<Vec<(Self, usize)>> {
        let mut spans = Vec::new();
        let mut reads = Vec::with_capacity(count);
        for (ids, bases, sizes, capacity) in groups {
            let layout = Arc::new(HostPageLayout::new(bases, sizes, capacity, &mut spans).ok()?);
            let size = layout.object_size;
            let mut seen = std::collections::HashSet::with_capacity(ids.len());
            for id in ids {
                if id >= capacity || !seen.insert(id) {
                    return None;
                }
                reads.push((Self::Page(layout.clone(), id), size));
            }
        }
        (reads.len() == count && disjoint(spans)).then_some(reads)
    }

    /// Checks that `size` bytes fit this destination.
    pub(super) fn validate(&self, size: usize) -> Result<(), String> {
        match self {
            ReadTarget::Ptr(ptr) => validate_ptr_range(*ptr, size),
            ReadTarget::Page(layout, page)
                if *page < layout.num_blocks && size == layout.object_size =>
            {
                Ok(())
            }
            ReadTarget::Page(..) => Err("Page destination does not match the layout".to_string()),
        }
    }

    /// Copies `src` to destination bytes `[at, at + src.len())`, splitting at layer
    /// boundaries for a page.
    ///
    /// # Safety
    /// `validate(size)` succeeded for a `size >= at + src.len()` and the memory is owned as
    /// described on `ReadTarget`.
    pub(super) unsafe fn write(&self, at: usize, src: &[u8]) {
        match self {
            ReadTarget::Ptr(ptr) => {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (ptr + at) as *mut u8, src.len())
            }
            ReadTarget::Page(layout, page) => {
                let mut layer = layout.starts.partition_point(|&start| start <= at) - 1;
                let (mut at, mut src) = (at, src);
                while !src.is_empty() {
                    let within = at - layout.starts[layer];
                    let len = src.len().min(layout.sizes[layer] - within);
                    let dst = layout.bases[layer] + page * layout.sizes[layer] + within;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst as *mut u8, len);
                    (at, src, layer) = (at + len, &src[len..], layer + 1);
                }
            }
        }
    }
}

fn disjoint(mut spans: Vec<(usize, usize)>) -> bool {
    spans.sort_unstable();
    spans.windows(2).all(|pair| pair[0].1 <= pair[1].0)
}
