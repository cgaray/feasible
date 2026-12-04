# Fish completion for feasible

set -l __feasible_subcommands solve info iis convert verify mcp completions

# Subcommands
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a solve -d "Solve a model (default command)"
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a info -d "Print model size and structure"
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a iis -d "Explain an infeasible model (IIS)"
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a convert -d "Convert between MPS and LP files"
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a verify -d "Verify a VIPR proof certificate"
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a mcp -d "Run MCP server over stdio"
complete -c feasible -n "not __fish_seen_subcommand_from $__feasible_subcommands" -a completions -d "Print shell completion script"

# Solve options (active when no other subcommand or when using `solve`)
set -l __feasible_is_solve "not __fish_seen_subcommand_from info iis convert verify mcp completions"

complete -c feasible -n "$__feasible_is_solve" -s t -l time-limit -x -d "Stop after SECS seconds"
complete -c feasible -n "$__feasible_is_solve" -s j -l threads -x -d "Number of threads to use"
complete -c feasible -n "$__feasible_is_solve" -l mip-gap -x -d "Relative MIP optimality gap"
complete -c feasible -n "$__feasible_is_solve" -l node-limit -x -d "Stop MIP search after N nodes"
complete -c feasible -n "$__feasible_is_solve" -l pool-limit -x -d "Retain up to N feasible MIP incumbents"
complete -c feasible -n "$__feasible_is_solve" -s o -l output -r -F -d "Write solution to FILE"
complete -c feasible -n "$__feasible_is_solve" -l start -r -F -d "Initial MIP start solution file"
complete -c feasible -n "$__feasible_is_solve" -s f -l format -x -a "human kv json" -d "Result output format"
complete -c feasible -n "$__feasible_is_solve" -s q -l quiet -d "Suppress live progress table"
complete -c feasible -n "$__feasible_is_solve" -l relax -d "Solve the LP relaxation"
complete -c feasible -n "$__feasible_is_solve" -l barrier -d "Solve LPs with interior-point method"
complete -c feasible -n "$__feasible_is_solve" -l pdlp -d "Solve LPs with first-order PDLP method"
complete -c feasible -n "$__feasible_is_solve" -l no-presolve -d "Disable presolve reductions"
complete -c feasible -n "$__feasible_is_solve" -l no-concurrent -d "Disable concurrent LP racing"
complete -c feasible -n "$__feasible_is_solve" -l no-symmetry -d "Disable MIP symmetry breaking"
complete -c feasible -n "$__feasible_is_solve" -l sensitivity -d "Print LP objective and RHS sensitivity ranges"
complete -c feasible -n "$__feasible_is_solve" -l exact -d "Solve LP or MIP exactly in rational arithmetic"
complete -c feasible -n "$__feasible_is_solve" -l certificate -r -F -d "Write VIPR verification certificate"
complete -c feasible -n "$__feasible_is_solve" -l fixed-mps -d "Read input as fixed-format MPS"
complete -c feasible -n "$__feasible_is_solve" -l print-solution -d "Print non-zero variable values"
complete -c feasible -n "$__feasible_is_solve" -l check -d "Print constraint and bound violations"
complete -c feasible -n "$__feasible_is_solve" -l verbose -d "Print solver log to stderr"
complete -c feasible -n "$__feasible_is_solve" -s h -l help -d "Print help"
complete -c feasible -n "$__feasible_is_solve" -s V -l version -d "Print version"

# iis options
complete -c feasible -n "__fish_seen_subcommand_from iis" -s t -l time-limit -x -d "Stop after SECS seconds"

# convert options
complete -c feasible -n "__fish_seen_subcommand_from convert" -l fixed-mps -d "Read input as fixed-format MPS"

# verify options
complete -c feasible -n "__fish_seen_subcommand_from verify" -s f -l format -x -a "human kv json" -d "Result output format"
complete -c feasible -n "__fish_seen_subcommand_from verify" -s h -l help -d "Print help"

# completions subcommand
complete -c feasible -n "__fish_seen_subcommand_from completions" -f -a "bash zsh fish" -d "Target shell"
