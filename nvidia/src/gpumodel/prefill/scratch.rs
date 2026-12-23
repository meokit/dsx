//! Views never free their parent. The parent Buf and all views live inside
//! the same PrefillBufs / AuxPrefill. Only same-stream operations may
//! overlay phases; side-stream upload buffers are deliberately excluded.
use super::*;

pub(super) struct Scratch {
    pub(super) ptr: u64,
    _owned: Option<Buf>,
}

pub(super) fn enabled() -> bool {
    std::env::var("DSX_PP_OVERLAY").is_ok_and(|v| v == "1")
}

struct Layout {
    cursor: usize,
    end: usize,
}

impl Layout {
    fn carve(&mut self, bytes: usize) -> Option<usize> {
        let start = self.cursor.checked_add(255)? & !255;
        let end = start.checked_add(bytes)?;
        if end > self.end {
            return None;
        }
        self.cursor = end;
        Some(start)
    }
}

pub(super) struct Overlay<'a> {
    parent: &'a Buf,
    layout: Layout,
    saved: usize,
}

impl<'a> Overlay<'a> {
    pub(super) fn new(parent: &'a Buf, prefix: usize, enable: bool) -> Self {
        Self {
            parent,
            layout: Layout {
                cursor: prefix,
                end: if enable { parent.bytes } else { 0 },
            },
            saved: 0,
        }
    }

    pub(super) fn alloc(&mut self, g: &Gpu, bytes: usize) -> Result<Scratch> {
        if let Some(offset) = self.layout.carve(bytes) {
            self.saved += bytes;
            Ok(Scratch {
                ptr: self.parent.ptr + offset as u64,
                _owned: None,
            })
        } else {
            let b = g.alloc(bytes)?;
            Ok(Scratch {
                ptr: b.ptr,
                _owned: Some(b),
            })
        }
    }

    pub(super) fn saved(&self) -> usize {
        self.saved
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn respects_prefix_aligns_and_falls_back() {
        let mut l = Layout {
            cursor: 257,
            end: 1024,
        };
        assert_eq!(l.carve(3), Some(512));
        assert_eq!(l.carve(257), None);
        assert_eq!(l.carve(usize::MAX), None);
        assert_eq!(l.carve(256), Some(768));
        assert_eq!(l.carve(1), None);
    }
    #[test]
    fn flash_four_way_fits() {
        let t = 9728;
        let d = 5120;
        let i = 2304;
        let mut q = Layout {
            cursor: t * d * 4,
            end: t * 32768 * 4,
        };
        for n in [2 * d, 2 * d, 4 * i, 4 * i, 2 * i, 4 * d, 4 * d] {
            assert!(q.carve(t * n).is_some());
        }
        let mut r = Layout {
            cursor: 0,
            end: t * 8192 * 4,
        };
        for n in [1280, 512, 512, 512, 512, 4096, 32] {
            assert!(r.carve(t * n * 4).is_some());
        }
        assert!(r.carve((t + 128) * 512 * 2).is_some());
    }
}
