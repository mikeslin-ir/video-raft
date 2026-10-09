# Shared launcher naming. Source after setting RUN_NAME and before OUTPUT_DIR.
# CLI overrides the environment/default; preserve arguments for the Python CLI.
run_name_args=("$@")
for ((run_name_i=0; run_name_i<${#run_name_args[@]}; run_name_i++)); do
  case "${run_name_args[run_name_i]}" in
    --run-name|--run_name)
      if ((run_name_i + 1 >= ${#run_name_args[@]})); then
        echo 'error: --run-name requires a value' >&2
        exit 2
      fi
      run_name_i=$((run_name_i + 1))
      RUN_NAME="${run_name_args[run_name_i]}"
      ;;
    --run-name=*|--run_name=*) RUN_NAME="${run_name_args[run_name_i]#*=}" ;;
  esac
done
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
  echo 'error: run name must start with a letter or digit and contain only letters, digits, dots, underscores, or hyphens' >&2
  exit 2
fi
