# syntax=docker/dockerfile:1
FROM node:22.14.0-bookworm-slim@sha256:745403dc46b5ab4c998502b07a12cbf020cf2c30645427a68ec0718f02d647de AS node
FROM python:3.12.12-bookworm@sha256:6760942332f453ec141ea470fa3bfb790e84e11edcf0b6331b98bee6091a7b69 AS tools
COPY install_tools.py install_ripgrep.py container-task.txt container-graph.txt /opt/bootstrap/
RUN python /opt/bootstrap/install_ripgrep.py && \
    python /opt/bootstrap/install_tools.py runtime /opt/agent-eval-swerex && \
    pip install --no-cache-dir tree-sitter==0.21.3 tree-sitter-languages==1.10.2
FROM tools AS graphtools
ARG GRAPH_REV
ARG GRAPH_VERSION
RUN python /opt/bootstrap/install_tools.py graphify /opt/agent-eval-graphify "$GRAPH_REV" "$GRAPH_VERSION"
FROM tools AS task
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && \
    ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
WORKDIR /testbed
ADD source.tar /testbed/
RUN git init -q && git config user.name evaluator && git config user.email evaluator@localhost && \
    git add --force . && GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
    git commit -qm 'Pinned evaluation source' && \
    printf '\n__pycache__/\n*.pyc\nnode_modules/\n' >> .git/info/exclude
ARG PROJECT_KIND
RUN case "$PROJECT_KIND" in \
      npm) npm ci --no-audit --no-fund ;; \
      pnpm) npm install -g pnpm@10.15.0 && pnpm install --frozen-lockfile ;; \
      python) true ;; *) exit 1 ;; esac
ENV PIP_NO_INDEX=1 npm_config_offline=true PYTHONDONTWRITEBYTECODE=1 CI=true
FROM task AS graph
COPY --from=graphtools /opt/agent-eval-graphify /opt/agent-eval-graphify
