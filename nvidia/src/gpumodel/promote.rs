// Opportunistic GGUF -> GPU promotions during decode. The CPU/peer remains
// responsible until the normal swap completion event has fired.
use super::*;
use crate::experts::DirectReader;
use crate::gpu::HostBuf;
use std::collections::HashSet;
use std::sync::mpsc::{Receiver, Sender, channel};
type Key = (usize, usize);
type Regions = [(usize, usize); 3];
struct Page {
    buf: HostBuf,
    offsets: Regions,
}
type Job = (Key, Page, Regions);
pub(super) struct Promotions {
    free: Vec<Page>,
    loading: HashSet<Key>,
    ready: HashMap<Key, Page>,
    dma: HashMap<Key, Page>,
    tx: Sender<Job>,
    rx: Receiver<(Key, Page, bool)>,
    limit: usize,
    started: usize,
    done: usize,
}
impl Promotions {
    pub fn new(m: &Model, limit: usize) -> Result<Self> {
        let crate::model::Source::Gguf(g) = &m.src else {
            bail!("GPU promotions require GGUF")
        };
        let reader = DirectReader::open(g)?;
        let max = m
            .layers
            .iter()
            .flat_map(|l| l.experts.iter())
            .map(|x| {
                [&x.gate, &x.up, &x.down]
                    .iter()
                    .map(|a| (a.bytes().len() + 4095).next_multiple_of(4096))
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0);
        anyhow::ensure!(max > 0 && max < 128 << 20);
        let mut free = Vec::new();
        for _ in 0..limit * 3 {
            free.push(Page {
                buf: HostBuf::new(max)?,
                offsets: [(0, 0); 3],
            });
        }
        let (tx, jobs) = channel::<Job>();
        let (resp, rx) = channel();
        std::thread::Builder::new()
            .name("dsx-promote".into())
            .spawn(move || {
                // Requests carry integer offsets into the GGUF maps, never borrowed slices.
                // The reader owns its file handles and never dereferences these addresses.
                for (key, mut page, regions) in jobs {
                    let mut off = 0;
                    let mut ok = true;
                    for (i, (p, len)) in regions.into_iter().enumerate() {
                        let end = off + (len + 4095).next_multiple_of(4096);
                        let dst = &mut page.buf.as_mut_slice::<u8>()[off..end];
                        match reader.read_address(p, len, dst) {
                            Ok(skip) => page.offsets[i] = (off + skip, len),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                        off = end;
                    }
                    if resp.send((key, page, ok)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            free,
            loading: HashSet::new(),
            ready: HashMap::new(),
            dma: HashMap::new(),
            tx,
            rx,
            limit,
            started: 0,
            done: 0,
        })
    }
    pub fn poll(&mut self) {
        for (_, page) in self.ready.drain() {
            self.free.push(page)
        }
        while let Ok((key, page, ok)) = self.rx.try_recv() {
            self.loading.remove(&key);
            if ok {
                self.ready.insert(key, page);
            } else {
                self.free.push(page)
            }
        }
    }
    pub fn request(&mut self, key: Key, m: &Model) {
        if self.loading.len() >= self.limit
            || self.loading.contains(&key)
            || self.dma.contains_key(&key)
        {
            return;
        }
        let Some(page) = self.free.pop() else { return };
        let x = &m.layers[key.0].experts[key.1];
        let parts = [&x.gate, &x.up, &x.down].map(|a| {
            let b = a.bytes();
            (b.as_ptr() as usize, b.len())
        });
        if self.tx.send((key, page, parts)).is_ok() {
            self.loading.insert(key);
            self.started += 1;
        }
    }
    pub fn raw(&self, key: Key) -> Option<[&[u8]; 3]> {
        let page = self.ready.get(&key)?;
        let buf = page.buf.as_slice::<u8>();
        Some(page.offsets.map(|(i, n)| &buf[i..i + n]))
    }
    pub fn retain_dma(&mut self, key: Key) {
        if let Some(page) = self.ready.remove(&key) {
            self.dma.insert(key, page);
        }
    }
    pub fn release(&mut self, key: Key) {
        if let Some(page) = self.dma.remove(&key) {
            self.free.push(page);
            self.done += 1;
            if self.done == 1 || self.done % 250 == 0 {
                eprintln!("promote: {} loaded / {} requested", self.done, self.started);
            }
        }
    }
}
