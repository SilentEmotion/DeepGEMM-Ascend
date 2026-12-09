# EP64 URMA Dispatch + V5 execution plan

Approved design: `docs/specs/2026-12-09-urma-dispatch-v5-design.md`.

1. Reuse the native V5 scheduler and independent Combine jetty in the EP64 Dispatch kernel. Extend the Dispatch layout and JIT contract, grouped source-row consumption, phase drains, and completion publication. Keep the supported new case explicit: EP64 full, LL1 Flash BS1024 balanced. Preserve existing off/MTE and TileXR behavior. Main agent owns the coupled kernel/Host edits.
2. Extend Python and Host validation to expose the supported combination and retain errors for unsupported shapes/modes. Add focused CPU tests for source-row coverage, V5 phase scheduling and API forwarding. Reuse existing tests; avoid a new harness.
3. Review the final coupled diff independently before Git delivery. Use workspace Author/Committer SilentEmotion. Push a task-owned candidate branch without changing PR3's branch.
4. Inspect target-matched headers and build in `deepep_test_zzy` on the new eight hosts, using an isolated environment. Record exact commit, wheel and device compile results. No shared package replacement or unrelated process cleanup.
5. Apply the approved one-time fixed-script parameter extension and freeze it. Reuse Event timing, driver, runner and cache; select all machine/runtime details in job JSON.
6. Wait up to 300 seconds with 5-second occupancy checks, validate final output outside timing, then measure EP64 BS1024 balanced with 10 warmups and 5 batches of 20 calls. Report mean of batch rank maxima, median and worst rank/host/device. No profiler/timer or routine intermediate-route assertions.

Stop on a failed dependent stage and diagnose saved evidence before replay. Retain old runs and task-owned receipts. This candidate is an extension of PR3 and must be labelled accordingly.
