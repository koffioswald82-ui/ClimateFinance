#!/bin/zsh
set -eu
cd "${0:A:h}"
source ./env.sh
url=http://127.0.0.1:8537
if ! curl --silent --fail "$url/_stcore/health" >/dev/null; then
    if [[ ! -x .venv/bin/python ]]; then
        echo 'Run make setup from the ClimateFinance directory first.'
        exit 1
    fi
    .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8537 &
    server_pid=$!
    for attempt in {1..40}; do
        curl --silent --fail "$url/_stcore/health" >/dev/null && break
        sleep 0.5
    done
    curl --silent --fail "$url/_stcore/health" >/dev/null || exit 1
    open "$url"
    wait "$server_pid"
else
    open "$url"
fi
