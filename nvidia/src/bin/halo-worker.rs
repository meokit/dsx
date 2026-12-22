fn main() -> anyhow::Result<()> {
    let a: Vec<_> = std::env::args().collect();
    anyhow::ensure!(a.len() == 3, "halo-worker PACK SHA256");
    dsx::peer::serve(&a[1], &a[2])
}
