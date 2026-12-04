# Bash completion for feasible

_feasible_model_files() {
  local cur="$1"
  local files
  files=$(compgen -f -X '!*.@(mps|lp|mps.gz|lp.gz)' -- "$cur")
  local dirs
  dirs=$(compgen -d -- "$cur")
  if [[ -n "$files" || -n "$dirs" ]]; then
    COMPREPLY=( $files $dirs )
  else
    COMPREPLY=( $(compgen -f -- "$cur") )
  fi
}

_feasible() {
  local cur prev cmd
  cur="${COMP_WORDS[COMP_CWORD]}"
  prev="${COMP_WORDS[COMP_CWORD-1]}"
  cmd="${COMP_WORDS[1]}"

  local subcommands="solve info iis convert verify mcp completions"
  local solve_opts="-t --time-limit -j --threads --mip-gap --node-limit --pool-limit -o --output --start -f --format -q --quiet --relax --barrier --pdlp --no-presolve --no-concurrent --no-symmetry --sensitivity --exact --certificate --fixed-mps --print-solution --check --verbose -h --help -V --version"

  case "$prev" in
    -f|--format)
      COMPREPLY=( $(compgen -W "human kv json" -- "$cur") )
      return 0
      ;;
    -o|--output|--start|--certificate)
      COMPREPLY=( $(compgen -f -- "$cur") )
      return 0
      ;;
    -t|--time-limit|-j|--threads|--mip-gap|--node-limit|--pool-limit)
      COMPREPLY=()
      return 0
      ;;
  esac

  if [[ $COMP_CWORD -eq 1 ]]; then
    if [[ "$cur" == -* ]]; then
      COMPREPLY=( $(compgen -W "$solve_opts" -- "$cur") )
    else
      local cmds
      cmds=$(compgen -W "$subcommands" -- "$cur")
      _feasible_model_files "$cur"
      COMPREPLY=( $cmds "${COMPREPLY[@]}" )
    fi
    return 0
  fi

  case "$cmd" in
    info)
      _feasible_model_files "$cur"
      ;;
    iis)
      if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "-t --time-limit" -- "$cur") )
      else
        _feasible_model_files "$cur"
      fi
      ;;
    convert)
      if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "--fixed-mps" -- "$cur") )
      else
        _feasible_model_files "$cur"
      fi
      ;;
    verify)
      if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "-f --format -h --help" -- "$cur") )
      else
        COMPREPLY=( $(compgen -f -- "$cur") )
      fi
      ;;
    mcp)
      COMPREPLY=()
      ;;
    completions)
      if [[ $COMP_CWORD -eq 2 ]]; then
        COMPREPLY=( $(compgen -W "bash zsh fish" -- "$cur") )
      fi
      ;;
    solve|*)
      if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "$solve_opts" -- "$cur") )
      else
        _feasible_model_files "$cur"
      fi
      ;;
  esac
}

complete -o filenames -F _feasible feasible
