# Security and privacy

## Report a sensitive issue

On GitHub, open **Security → Report a vulnerability** in this repository.
Keep sensitive details out of public issues, discussions and pull requests.

Include the affected revision, supported platform, expected behavior and
a minimal synthetic reproduction. Exclude real prompts, replies, provider
records, credentials, environment dumps and local paths. The initial
support target is the current development branch on Linux and Python 3.14.

## Keep evaluation evidence private

- Try the offline examples first. A live operation requires a separate,
  explicit decision about access, budget, retention and disclosure.
- Use a dedicated private directory outside the source checkout. Keep
  profiles, ledgers, original inputs, outputs and backups there. Capture
  files are sensitive and have no built-in encryption or expiry.
- Treat model output and tool arguments as untrusted data. Run code only
  through an appropriate isolated execution environment. Keep secrets and
  grading references outside participant workspaces.
- Investigate interrupted or uncertain operations before further dispatch.
  A missing reply cannot establish whether the provider processed the call.

## Limits of the execution and accounting controls

HumanEval is intended for reviewed inputs on a trusted Linux research
machine. Isolation limits the program's access to the host. The tests
share the program's interpreter, so a hostile program can falsify its own
grade. Do not use this grade to certify adversarial submissions.

Use a trusted working directory, owner-only profiles and the managed
`Access` interface. Lower-level adapters and third-party callbacks do
not enforce managed approvals, accounting or capture. Restrict access to
the profile and review the rates and provider limit before each operation.
Reservations depend on operator settings and can differ from final charges.
A CLI may expose arguments, including instructions, to local process
inspection. Keep sensitive content out of arguments. Treat responses as
untrusted data when displaying them or piping them to other applications.

If the private reporting option is missing, request a private channel
without describing the issue publicly. Wait until you have that channel
before sharing any details.
