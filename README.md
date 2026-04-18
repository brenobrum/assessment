# Assessment

Este repositório contém a minha solução para o teste técnico de Dev Backend Sênior da Tacitron.

O software foi desenvolvido por mim, Breno da Veiga Brum, com apoio do Cursor para dar mais agilidade ao processo.

As escolhas técnicas e de design foram feitas por mim, e a implementação foi assistida pelo Cursor.

O repositório foi dividido em 3 pastas, e cada etapa do desafio está em uma delas:

- `1_agent_api`
- `2_snippet_refactor`
- `3_system_design`

Cada pasta contém um `README.md` com o enunciado do desafio e a respectiva solução.

A raiz do projeto contém um `Makefile` para rodar os serviços.

Tudo o que for necessário executar tem um comando `make`, incluindo as dependências definidas em `docker-compose`, para facilitar a execução.

As variáveis de ambiente da API já estão descritas em `1_agent_api/env.tmpl` e `1_agent_api/env.example`.

Para rodar localmente, basta preencher `OPENAI_API_KEY` em `1_agent_api/.env`. Se esse arquivo ainda não existir, o `make local` cria automaticamente um `.env` a partir de `1_agent_api/env.tmpl`.