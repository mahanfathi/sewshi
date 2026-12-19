#compdef sewshi
# Tab completion for sewshi in zsh: commands, options, models, thinking levels, sessions, tests.
# ~/.zshrc sources this file after oh-my-zsh has run compinit. It is only glue: each <tab> hands the
# words and the cursor to `sewshi __complete` (sewshi/complete.py), which answers from the same parser
# and registry as the command itself, so nothing here changes when commands or models do.

typeset -g _sewshi_bin=${${(%):-%x}:A:h:h:h}/.venv/bin/sewshi

_sewshi() {
  # The words after `sewshi`, the cursor's one cut at the cursor. A matcher-list (oh-my-zsh sets three)
  # calls this once per matcher: the first answer serves them all, and is dropped when the <tab> ends.
  # The key is set only once the answer is in, so a <tab> cut short by ctrl+c leaves nothing behind.
  local -a line=("${(@)words[2,-1]}")
  line[CURRENT-1]=$PREFIX
  local key="${(pj:\0:)line}"$'\0'$CURRENT
  if [[ $key != "${_sewshi_key-}" ]]; then
    unset _sewshi_key
    typeset -ga _sewshi_answer
    _sewshi_answer=("${(@f)$("$_sewshi_bin" __complete zsh $((CURRENT - 2)) -- "${line[@]}" 2>/dev/null </dev/null)}")
    typeset -g _sewshi_key=$key
    comppostfuncs+=(_sewshi_forget)
  fi
  local -a head=("${(@ps:\t:)_sewshi_answer[1]}") items=("${(@)_sewshi_answer[2,-1]}")  # kind tag label prefix
  [[ -n ${head[4]-} ]] && compset -P "${(b)head[4]}"  # --effort=me, -eme: complete what follows the option
  local format
  case ${head[1]-} in
    words)   _describe -V -t "$head[2]" "$head[3]" items ;;
    files)   _files ;;
    dirs)    _directories ;;
    message)  # in the user's message style; without one (oh-my-zsh sets none), plain
      if zstyle -s ":completion:${curcontext}:messages" format format ||
         zstyle -s ":completion:${curcontext}:descriptions" format format; then
        _message "$head[3]"
      else
        _message -r "$head[3]"
      fi ;;
    *)       return 1 ;;
  esac
}

_sewshi_forget() { unset _sewshi_key; }

# Each candidate on its own row, in sewshi's order: grouping -e with --effort would sort the rows,
# making --auto (approve everything) the first pick.
zstyle ':completion:*:*:sewshi:*' list-grouped false
compdef _sewshi sewshi
