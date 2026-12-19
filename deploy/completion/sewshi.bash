# Tab completion for sewshi in bash: commands, options, models, thinking levels, sessions, tests.
# ~/.bashrc sources this file (after bash-completion, which it uses when present). It is only glue: each
# <tab> hands the line and the cursor to `sewshi __complete` (sewshi/complete.py), which splits the
# line the way bash does and answers from the same parser and registry as the command itself.

_sewshi_bin=$(readlink -f -- "${BASH_SOURCE[0]}")  # not cd: CDPATH could print into it
_sewshi_bin=${_sewshi_bin%/deploy/completion/*}/.venv/bin/sewshi

_sewshi() {
    local cur prev words cword
    if declare -F _init_completion >/dev/null; then
        _init_completion -n =: || return 0  # $VARS and redirections: bash-completion did them
    fi
    local -a answer
    mapfile -t answer < <("$_sewshi_bin" __complete bash "${COMP_TYPE:-9}" "${COLUMNS:-80}" \
        "${COMP_WORDBREAKS//[^=:]/}" "$COMP_POINT" -- "$COMP_LINE" 2>/dev/null </dev/null)
    local kind=${answer[0]-}
    case ${kind%%$'\t'*} in
        words) COMPREPLY=("${answer[@]:1}") ;;
        files) _sewshi_paths -f "${2-}" "${answer[@]:1:3}" ;;
        dirs) _sewshi_paths -d "${2-}" "${answer[@]:1:3}" ;;
    esac
}

# Paths, completed the way bash completes them for ls and cd: $2 is readline's word (what <tab>
# replaces), $3 the path typed so far. Usually readline's word is the path, and compgen gets it as
# readline has it (quotes and all). Otherwise readline split the path at a ':' ($4: what it keeps),
# or replaces more than the path ($5: --cd= when '=' is no word break, or -C in -Csom); then each reply
# is readline's word as typed plus what compgen added, so a ~ or $HOME stays as the user wrote it.
_sewshi_paths() {
    local flag=$1 word=${2-} path=${3-} match added
    local -a found dirs
    local -A directory=()
    compopt +o nosort 2>/dev/null  # paths in the usual order; sewshi's own lists keep theirs
    if [[ -z ${4-}${5-} ]]; then
        compopt -o filenames 2>/dev/null
        mapfile -t COMPREPLY < <(compgen "$flag" -- "$word")
        return 0
    fi
    compopt +o filenames 2>/dev/null  # readline could not tell what is a directory: add the / here
    mapfile -t found < <(compgen "$flag" -- "$path")
    [[ $flag == -d ]] && dirs=("${found[@]}") || mapfile -t dirs < <(compgen -d -- "$path")
    for match in "${dirs[@]}"; do directory[$match]=1; done
    COMPREPLY=()
    for match in "${found[@]}"; do
        [[ $match == "$path"* ]] || continue  # a case-folded match: readline could not put it in
        added=${match:${#path}}
        [[ -n $added ]] && printf -v added %q "$added"
        if [[ ${directory[$match]-} ]]; then
            added+=/
            compopt -o nospace 2>/dev/null
        fi
        COMPREPLY+=("$word$added")
    done
}

complete -o nosort -F _sewshi sewshi 2>/dev/null || complete -F _sewshi sewshi
