//! Where a read lands: one caller-owned byte range, or one page of a page-major host pool
//! whose layers live in separate allocations.

use super::*;

/// Per-layer segments of a page-major host pool: page `p` of layer `l` is the
/// `sizes[l]` bytes at `bases[l] + p * sizes[l]`, and a page object is the layers'
/// blocks in layer order.
pub(super) struct PageLayout {
    bases: Vec<usize>,
    sizes: Vec<usize>,
    /// Offset of each layer's block inside the object.
    starts: Vec<usize>,
    num_blocks: usize,
}

impl PageLayout {
    /// Rejects empty or zero-sized layers, null or wrapping address ranges, and layers
    /// whose `num_blocks` pages overlap each other. Addresses cannot be checked for being
    /// allocated; that is the caller's contract (see `batch_read_into_pages`).
    pub(super) fn new(
        bases: Vec<usize>,
        sizes: Vec<usize>,
        num_blocks: usize,
    ) -> Result<Self, String> {
        let invalid = || "Invalid page layout".to_string();
        if bases.is_empty() || bases.len() != sizes.len() || num_blocks == 0 {
            return Err(invalid());
        }
        let mut starts = Vec::with_capacity(sizes.len());
        let mut spans = Vec::with_capacity(sizes.len());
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
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err("Page layout layers overlap".to_string());
        }
        Ok(Self {
            bases,
            sizes,
            starts,
            num_blocks,
        })
    }

    pub(super) fn object_size(&self) -> usize {
        self.starts.last().unwrap() + self.sizes.last().unwrap()
    }
}

/// Destination of one read. The owner of the memory guarantees it stays allocated and is
/// written by nobody else until the read future completes or is dropped.
#[derive(Clone)]
pub(super) enum Dst {
    Ptr(usize),
    Page(Arc<PageLayout>, usize),
}

impl Dst {
    /// Checks that `size` bytes fit this destination.
    pub(super) fn validate(&self, size: usize) -> Result<(), String> {
        match self {
            Dst::Ptr(ptr) => validate_ptr_range(*ptr, size),
            Dst::Page(layout, page)
                if *page < layout.num_blocks && size == layout.object_size() =>
            {
                Ok(())
            }
            Dst::Page(..) => Err("Page destination does not match the layout".to_string()),
        }
    }

    /// Copies `src` to destination bytes `[at, at + src.len())`, splitting at layer
    /// boundaries for a page.
    ///
    /// # Safety
    /// `validate(size)` succeeded for a `size >= at + src.len()` and the memory is owned as
    /// described on `Dst`.
    pub(super) unsafe fn write(&self, at: usize, src: &[u8]) {
        match self {
            Dst::Ptr(ptr) => {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (ptr + at) as *mut u8, src.len())
            }
            Dst::Page(layout, page) => {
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
