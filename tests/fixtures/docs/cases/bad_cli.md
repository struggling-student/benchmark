# Bad CLI

Run `bench nosuch --x` to fail.
Flag check: `bench check --nope`

```sh
bench run --engine x --bogus 1
cd bench && ls
bench --log-level DEBUG run --engine x --checkpoint fp32 \
  --placement ddr-1s --workload smoke --warmup 1 --missing-flag
```
