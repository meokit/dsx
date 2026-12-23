//! Fixed-budget physical pages, transferred between expert and KV VA ranges.
//! Only the engine thread changes mappings, at a drained stream boundary.
use super::*;
use anyhow::ensure;
pub(crate) const PAGE: usize = 8 << 20;
struct Page {
    handle: u64,
    owner: i32,
}
impl Drop for Page {
    fn drop(&mut self) {
        unsafe {
            cu::cuMemRelease(self.handle);
        }
    }
}
pub(super) struct Region {
    owner: i32,
    pages: Vec<Page>,
}
fn location(id: i32) -> cu::CUmemLocation {
    cu::CUmemLocation {
        type_: cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
        id,
    }
}
impl Gpu {
    pub(crate) fn reserve_vm(&self, bytes: usize, back: bool) -> Result<Buf> {
        self.reserve_prefix(bytes, if back { bytes } else { 0 })
    }
    pub(crate) fn reserve_prefix(&self, bytes: usize, resident: usize) -> Result<Buf> {
        ensure!(resident <= bytes, "invalid mapped prefix");
        ensure!(
            bytes > 0 && (0..=1).contains(&self.ordinal),
            "VMM requires GPUs 0,1 and nonzero capacity"
        );
        self.bind();
        let mut ptr = 0;
        let cap = bytes.next_multiple_of(PAGE);
        let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = location(self.ordinal);
        let mut gran = 0;
        unsafe {
            check(
                cu::cuMemGetAllocationGranularity(
                    &mut gran,
                    &prop,
                    cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                ),
                "VMM granularity",
            )?;
            ensure!(PAGE % gran == 0, "incompatible VMM page size");
            check(
                cu::cuMemAddressReserve(&mut ptr, cap, 0, 0, 0),
                "reserve VA",
            )?;
        }
        let mut b = Buf {
            ptr,
            bytes,
            ctx: self.ctx,
            vm: Some(Box::new(Region {
                owner: self.ordinal,
                pages: Vec::with_capacity(cap / PAGE),
            })),
        };
        if resident > 0 {
            for _ in 0..resident.div_ceil(PAGE) {
                let mut handle = 0;
                unsafe {
                    check(
                        cu::cuMemCreate(&mut handle, PAGE, &prop, 0),
                        "create physical page",
                    )?;
                }
                let page = Page {
                    handle,
                    owner: self.ordinal,
                };
                b.map_tail(&page)?;
                b.vm.as_mut().unwrap().pages.push(page);
            }
        }
        Ok(b)
    }
}
impl Buf {
    pub(crate) fn mapped(&self) -> usize {
        self.vm
            .as_ref()
            .map_or(self.bytes, |v| v.pages.len() * PAGE)
    }
    fn map_tail(&self, page: &Page) -> Result<()> {
        let v = self.vm.as_ref().unwrap();
        let off = v.pages.len() * PAGE;
        ensure!(
            off < self.bytes && page.owner == v.owner,
            "invalid VMM transfer"
        );
        let addr = self.ptr + off as u64;
        let access = [0, 1].map(|id| cu::CUmemAccessDesc {
            location: location(id),
            flags: cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        });
        unsafe {
            check(cu::cuCtxSetCurrent(self.ctx), "bind virtual buffer")?;
            check(
                cu::cuMemMap(addr, PAGE, 0, page.handle, 0),
                "map physical page",
            )?;
            if let Err(e) = check(
                cu::cuMemSetAccess(addr, PAGE, access.as_ptr(), 2),
                "VMM access",
            ) {
                cu::cuMemUnmap(addr, PAGE);
                return Err(e);
            }
        }
        Ok(())
    }
    pub(crate) fn transfer_tail(&mut self, dst: &mut Buf) -> Result<()> {
        let v = self.vm.as_mut().unwrap();
        let page = v
            .pages
            .last()
            .ok_or_else(|| anyhow::anyhow!("VMM pool exhausted"))?;
        // Map first, so a failed mapping leaves the source usable.
        dst.map_tail(page)?;
        let src = self.ptr + ((v.pages.len() - 1) * PAGE) as u64;
        unsafe {
            if let Err(e) = check(cu::cuMemUnmap(src, PAGE), "detach source") {
                cu::cuMemUnmap(dst.ptr + dst.mapped() as u64, PAGE);
                return Err(e);
            }
        }
        dst.vm.as_mut().unwrap().pages.push(v.pages.pop().unwrap());
        Ok(())
    }
    pub(super) fn free_vm(&mut self) {
        let v = self.vm.take().unwrap();
        unsafe {
            for i in 0..v.pages.len() {
                cu::cuMemUnmap(self.ptr + (i * PAGE) as u64, PAGE);
            }
            cu::cuMemAddressFree(self.ptr, self.bytes.next_multiple_of(PAGE));
        }
    }
}
