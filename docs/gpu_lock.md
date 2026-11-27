# GPU lock (CLAUDE.md rule 4: one heavy GPU job at a time)

Before starting a heavy job, check `nvidia-smi`, and check this file for a running entry.
Add a line when you start and remove it when you finish. Other projects on this machine share the GPU.

| started (IST) | job | owner / project | expected end |
|---|---|---|---|
| _(none)_ | | | |
