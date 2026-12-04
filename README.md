# Bank Marketing — Modelos de ML, Streamlit e Governança de Dados

Laboratório de governança de dados aplicado ao dataset **Bank Marketing (UCI, Portugal)**.
Alvo: o cliente **aderiu ao depósito a prazo** (`y`). Autora: **Mayara**.

## Como rodar

```bash
pip install -r requirements.txt
python treinar.py        # gera resultados/ e experimentos/ (registro reprodutível)
streamlit run app.py     # abre o app
```

O app tenta `fetch_openml("bank-marketing", version=1)` (id 1461). Sem rede, usa a cópia versionada
`data/bank-full.csv` (SHA-256 `b44507c26634736d4a0619ec2d7c4b6ff56a2c63cbeb5176d3134e7b25e416f0`).

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `app.py` | App Streamlit (6 abas: Catálogo, Qualidade, Linhagem, Modelos, Monitoramento, Model Card) |
| `governanca.py` | Metadados, dicionário, `REGRAS` de validade, qualidade, minimização, treino, PSI, Model Card |
| `estilo.py` | Camada de apresentação: CSS, componentes (KPIs, seções, trilha de linhagem) e ajuste dos gráficos |
| `.streamlit/config.toml` | Tema: tipografia, superfícies e a paleta categórica dos gráficos (clara e escura) |
| `treinar.py` | Roda todos os experimentos do relatório |
| `data/bank-full.csv` | Dados (UCI bank-full, 45.211 linhas) |
| `experimentos/registro.jsonl`, `experimentos/runs/*.json` | Registro de experimentos (seed, hash dos dados e da divisão, parâmetros, métricas) |
| `experimentos/export/vAAAAMMDD-HHMMSS/` | Export do registro em CSV e Parquet (pasta versionada) |
| `logs/incidentes_qualidade.csv` | Log de incidentes de qualidade |
| `resultados/` | Números usados no relatório e dicionário exportado |
| `RELATORIO.md` / `.docx` | Respostas de todas as partes e roteiro da apresentação |

## Proveniência

- **Fonte:** UCI Machine Learning Repository, id 222; espelhado no OpenML como 'bank-marketing' (id 1461, versão 1) · DOI 10.24432/C5K306
- **Licença:** CC BY 4.0 (Creative Commons Atribuição 4.0): permite uso educacional e comercial, com citação
- **Citação:** Moro, S., Cortez, P. & Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. Decision Support Systems, 62, 22-31.
- **Período:** Maio/2008 a Novembro/2010 (linhas ordenadas por data; o ano NÃO está na base)
- **Proprietário:** Diretoria de Marketing de Varejo (dona do negócio e da finalidade) · **Curadora:** Mayara (curadora de dados do projeto, responde por catálogo e qualidade)

## Dicionário de dados

Classificações: Público, Interno, Pessoal, Pessoal sensível, Identificador.
"Sugerida" é a heurística automática por nome de coluna; "Final" é a decisão da curadoria.

| Coluna | Tipo | Descrição | Domínio | Sugerida | **Final** | Protegido | Justificativa (LGPD) |
|---|---|---|---|---|---|---|---|
| `age` | numérico | Idade do cliente em anos | 18 a 95 | Pessoal sensível | **Pessoal** | sim | Informação relacionada a pessoa natural identificável (art. 5, I). Idade não está no rol taxativo de dado sensível do art. 5, II, por isso foi rebaixada de 'Pessoal sensível'. Marcada como atributo protegido: pode gerar discriminação etária (art. 6, IX), então é monitorada no Model Card. |
| `job` | categórico | Profissão (12 categorias) | admin., blue-collar, ..., unknown | Pessoal | **Pessoal** | não | Dado pessoal (art. 5, I). Combinada com idade, estado civil e escolaridade permite singularizar clientes (998 combinações únicas), ou seja, contribui para reidentificação. |
| `marital` | categórico | Estado civil | married, single, divorced (viúvo conta como divorced) | Pessoal sensível | **Pessoal** | sim | Estado civil é dado pessoal (art. 5, I) mas não é sensível pelo art. 5, II. Diferente do German Credit, aqui não mistura sexo. Mantida como atributo protegido (art. 6, IX). |
| `education` | categórico | Escolaridade | primary, secondary, tertiary, unknown | Pessoal | **Pessoal** | não | Dado pessoal (art. 5, I); quase-identificador. |
| `default` | binário | Possui crédito em inadimplência? | yes/no | Pessoal | **Pessoal** | não | Dado pessoal financeiro (art. 5, I), protegido também por sigilo bancário (LC 105/2001). Não é sensível na LGPD, mas exige acesso restrito. |
| `balance` | numérico | Saldo médio anual em euros | -8.019 a 102.127 | Pessoal | **Pessoal** | não | Dado pessoal financeiro (art. 5, I) sob sigilo bancário. Valor quase contínuo: com idade e profissão torna 81% das linhas únicas, alto risco de reidentificação. |
| `housing` | binário | Possui financiamento imobiliário? | yes/no | Pessoal | **Pessoal** | não | Dado pessoal financeiro (art. 5, I), sigilo bancário. |
| `loan` | binário | Possui empréstimo pessoal? | yes/no | Pessoal | **Pessoal** | não | Dado pessoal financeiro (art. 5, I), sigilo bancário. |
| `contact` | categórico | Canal do último contato | cellular, telephone, unknown | Identificador | **Pessoal** | não | A heurística marcou 'contact' como Identificador pelo nome, mas a coluna guarda só o TIPO de canal, não o número de telefone. Não identifica ninguém sozinha: é dado pessoal comum (art. 5, I). O número real existe no CRM e é Identificador, fora desta base. |
| `day` | numérico | Dia do mês do último contato | 1 a 31 | Interno | **Pessoal** | não | Registro de interação com o titular (art. 5, I). Sem o ano, não é possível reconstruir a data completa. |
| `month` | categórico | Mês do último contato | jan a dec | Interno | **Pessoal** | não | Registro de interação com o titular (art. 5, I). Também captura sazonalidade e mudanças de estratégia. |
| `duration` | numérico | Duração da última ligação em segundos | 0 a 4.918 | Interno | **Pessoal** | não | Dado de interação (art. 5, I). VAZAMENTO DE ALVO: só é conhecido depois da ligação, quando o resultado já existe. Não deve ser usado no modelo de priorização (os autores da base alertam para isso). |
| `campaign` | numérico | Nº de contatos nesta campanha (inclui o último) | >= 1 | Interno | **Pessoal** | não | Histórico de contato com o titular (art. 5, I). |
| `pdays` | numérico | Dias desde o contato da campanha anterior (-1 = nunca contatado) | -1 ou >= 1 | Interno | **Pessoal** | não | Histórico de contato (art. 5, I). -1 é valor sentinela, não um número de dias. |
| `previous` | numérico | Nº de contatos antes desta campanha | >= 0 | Interno | **Pessoal** | não | Histórico de contato (art. 5, I). |
| `poutcome` | categórico | Resultado da campanha anterior | success, failure, other, unknown | Interno | **Pessoal** | não | Histórico de contato (art. 5, I). 'unknown' é estrutural quando pdays = -1. |
| `y` | binário (alvo) | Aderiu ao depósito a prazo? | yes/no | Pessoal | **Pessoal** | não | Decisão do titular sobre um produto financeiro (art. 5, I). É o alvo, não entra como feature. |

## Deploy no Streamlit Community Cloud

1. Suba esta pasta para um repositório no GitHub (inclua `data/bank-full.csv`).
2. Em share.streamlit.io: **New app** → escolha o repositório → arquivo principal `app.py` → **Deploy**.
3. O `requirements.txt` já lista as dependências.
