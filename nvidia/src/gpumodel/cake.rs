// Optional FlashInfer SM120 V4.1 plugin. Keep the module loaded while
// asynchronous kernels may still be running on either CUDA stream.
use super::*;
use std::ffi::{CString, c_char, c_void};
pub(super) const MAIN: usize = 528;
pub(super) const EXTRA: usize = 288;
type Pack = unsafe extern "C" fn(*mut c_void, u64, u64, u64, i32, i32, i32, i32) -> i32;
type Decode = unsafe extern "C" fn(
    *mut c_void,
    u64,
    u64,
    u64,
    i32,
    u64,
    u64,
    i32,
    i32,
    u64,
    u64,
    i32,
    u64,
    usize,
    i32,
) -> i32;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}
pub(super) struct Cake {
    pack: Pack,
    decode: Decode,
    decode32: Decode,
}
impl Cake {
    pub(super) fn load(main: i32, peer: Option<i32>) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("DSX_CAKE_LIB") else {
            return Ok(None);
        };
        let path = CString::new(path.as_encoded_bytes())?;
        unsafe {
            let lib = dlopen(path.as_ptr(), 2);
            anyhow::ensure!(!lib.is_null(), "cannot load DSX_CAKE_LIB {path:?}");
            let init = dlsym(lib, c"dsx_cake_init".as_ptr());
            anyhow::ensure!(!init.is_null(), "Cake init missing");
            let init: unsafe extern "C" fn(i32, i32) -> i32 = std::mem::transmute(init);
            let rc = init(main, peer.context("Cake needs two SM120 GPUs")?);
            anyhow::ensure!(rc == 0, "Cake warmup CUDA error {rc}");
            let p = dlsym(lib, c"dsx_cake_pack".as_ptr());
            let d32 = dlsym(lib, c"dsx_cake_decode32".as_ptr());
            let d = dlsym(lib, c"dsx_cake_decode".as_ptr());
            anyhow::ensure!(
                !p.is_null() && !d.is_null() && !d32.is_null(),
                "DSX Cake bridge entry points missing"
            );
            eprintln!("Cake SM120: V4.1 FP8 528 B + FP4 288 B mixed KV");
            Ok(Some(Self {
                pack: std::mem::transmute::<*mut c_void, Pack>(p),
                decode32: std::mem::transmute::<*mut c_void, Decode>(d32),
                decode: std::mem::transmute::<*mut c_void, Decode>(d),
            }))
        }
    }
    pub(super) fn pack(
        &self,
        g: &Gpu,
        x: u64,
        dst: u64,
        ring: u64,
        pos: usize,
        w: usize,
        n: usize,
        extra: bool,
    ) -> Result<()> {
        let rc = unsafe {
            (self.pack)(
                g.stream.cast(),
                x,
                dst,
                ring,
                pos as i32,
                w as i32,
                n as i32,
                extra as i32,
            )
        };
        anyhow::ensure!(rc == 0, "Cake pack CUDA error {rc}");
        Ok(())
    }
    pub(super) fn decode(
        &self,
        g: &Gpu,
        q: u64,
        win: u64,
        wi: u64,
        w: usize,
        comp: u64,
        ci: u64,
        k: usize,
        pitch: usize,
        sink: u64,
        out: u64,
        n: usize,
        part: &Buf,
        heads: usize,
    ) -> Result<()> {
        let rc = unsafe {
            (if heads == 32 { self.decode32 } else { self.decode })(
                g.stream.cast(),
                q,
                win,
                wi,
                w as i32,
                comp,
                ci,
                k as i32,
                pitch as i32,
                sink,
                out,
                n as i32,
                part.ptr,
                part.bytes,
                if n >= 64 { 4 } else { 1 },
            )
        };
        anyhow::ensure!(
            rc == 0,
            "Cake decode CUDA error {rc} on GPU {} n={n} k={k}",
            g.ordinal
        );
        Ok(())
    }
}
