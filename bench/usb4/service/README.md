# TG89 default user services

These two units target the existing dual-5070 Ti and Halo installation.
They require the USB4 stream driver and read/write access to /dev/tbstream0
on both hosts. They wait for that endpoint and do not load kernel modules
or modify device permissions. Enable user lingering on both hosts for
startup without a login.

* Halo uses ~/repos/dsx-halo/hip/default with worker.sh, halo-worker-89
  and the tested persistent HIP worker.so. Keep the existing expert pack,
  rank and spill files referenced in worker.sh.
* The 9950X host uses ~/repos/ds-infer-research/sup/default with server.sh,
  dsx-server, libdsx_cake.so, full.sha and the 15,360-byte residency flags.
  The digest must match the worker pack. The model, rank and full.index
  use the existing paths in server.sh. Use a separate state directory
  from older KV layouts.

Install each unit in ~/.config/systemd/user on its own host, run
`systemctl --user daemon-reload`, then enable and start dsx-halo.service
first. Once its journal shows the expert pack is ready, enable and start
dsx-server.service. Stop any manually started process before taking over
its device. Check the HTTP health endpoint at http://127.0.0.1:18090/health
and verify a generation and matching Halo activity. Inspect logs with
`journalctl --user -u dsx-server.service` or the corresponding Halo unit.
For manual experiments stop the server service and then the Halo service
with systemctl. Killing the processes directly triggers automatic restarts.
