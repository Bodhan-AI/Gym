# Legacy agent re-ask environment server

Relays `/run` to one agent server, like [`legacy_agent`](../legacy_agent/README.md), and asks again when the
verifier says the answer cannot be graded as given. It reproduces benchmark harnesses that re-ask on a malformed
answer, such as Hard2Verify's: when the number of step verdicts differs from the number of steps, the authors
ask again with a prompt that states the step count, up to five calls in all.

How it works:

- The row carries `reask_input`: the input for a re-ask, a fresh conversation (not a follow-up turn).
- The verifier's result, returned in the agent's `/run` reply, carries `reask: true` when the answer has the wrong
  shape.
- While `reask` is true and fewer than `max_attempts` calls (default 5, the first one included) have been made,
  the server sends the row again with its input replaced by `reask_input`; nothing else in the row changes.
- It returns the last reply, with `reask_attempts` set to the number of calls made. The verifier's grade of that
  last answer is the score, so an answer still malformed after the last attempt is graded as it is.
- A failure reply (an error status or a `_ng_failure_class` row) is returned at once, without re-asking: a model
  or infrastructure fault is not a malformed answer.
- A row without `reask_input` is relayed once, unchanged, as `legacy_agent` would.

`default_episode_timeout_seconds` (six hours by default) bounds all attempts of an episode together; an episode
that outlives it ends with the same retryable deadline failure as `legacy_agent`. `/aggregate_metrics` is
forwarded to the agent.

```yaml
my_benchmark_environment_server:
  environment_servers:
    legacy_agent_reask:
      entrypoint: app.py
      agent_server:
        type: responses_api_agents
        name: my_benchmark_simple_agent
      max_attempts: 5
```

Only the last answer is kept in the rollout; earlier attempts are not saved, as in the Hard2Verify harness,
which grades its last answer.
