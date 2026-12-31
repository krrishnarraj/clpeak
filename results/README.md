# Reference runs

Saved runs, one file per machine, named by vendor and device. They are the
baselines to check a number against when it looks wrong -- see the root
`AGENTS.md` ("Is this number plausible?") -- and the data behind the README's
sample output and the screenshots (`tools/screenshots.sh`).

Produced by:

```
xpupeak -o results/<vendor>/<Device_Name>.json
```

Format: `docs/format-v4.md`. `--compare` and the app's Import (History) read
them. A run from hardware not listed here is welcome as a pull request.
