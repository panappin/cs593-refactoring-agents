ARG BASE_IMAGE=scratch
FROM ${BASE_IMAGE} AS checkout
USER root
ARG BASE_COMMIT
WORKDIR /testbed
# Preserve installed project dependencies and the original commit hash. The
# solver sees a shallow base with no other refs, upstream history or remotes.
RUN git reset --hard "$BASE_COMMIT" && git clean -fd && \
    git update-ref refs/heads/cs593-base "$BASE_COMMIT" && \
    git clone --quiet --no-local --no-checkout --single-branch --depth=1 --branch cs593-base \
      file:///testbed /tmp/cs593-shallow && \
    git -C /tmp/cs593-shallow remote remove origin && \
    if [ -f .git/info/exclude ]; then cp .git/info/exclude /tmp/cs593-shallow/.git/info/exclude; fi && \
    rm -rf /testbed/.git && mv /tmp/cs593-shallow/.git /testbed/.git && \
    rmdir /tmp/cs593-shallow && git reset --hard "$BASE_COMMIT" && \
    test "$(git rev-list --count --all)" = 1 && test -z "$(git status --porcelain)" && \
    rm -rf /logs /root/.python_history /root/.bash_history
FROM checkout AS runtime
COPY install_tools.py install_ripgrep.py container-task.txt container-graph.txt /opt/bootstrap/
RUN python3 -I /opt/bootstrap/install_ripgrep.py && \
    python3 -I /opt/bootstrap/install_tools.py runtime /opt/agent-eval-swerex
# The upstream edit tool treats these optional parsers as best-effort on task Python.
RUN (python3 -m pip install --no-cache-dir tree-sitter==0.21.3 || echo "Optional editor parser unavailable") && \
    (python3 -m pip install --no-cache-dir tree-sitter-languages==1.10.2 || echo "Optional editor language pack unavailable")
ENV PIP_NO_INDEX=1
FROM runtime AS graph
ARG GRAPH_REV
ARG GRAPH_VERSION
RUN PIP_NO_INDEX=0 python3 -I /opt/bootstrap/install_tools.py graphify /opt/agent-eval-graphify "$GRAPH_REV" "$GRAPH_VERSION"
