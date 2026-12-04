---
title: "Laboratório: Modelos de ML, Streamlit e Governança de Dados"
subtitle: "Dataset Bank Marketing (UCI, Portugal): aderiu ao depósito a prazo"
author: "Mayara"
lang: pt-BR
---

# Resumo

| Item | Resultado |
|---|---|
| Dataset | Bank Marketing (UCI 222 / OpenML 1461), 45.211 clientes, 16 atributos, alvo `y` |
| Desbalanceamento | 11,7% aderiram (5.289) e 88,3% não aderiram (39.922) |
| Índice de qualidade | **99,5%** (completude 97,9%, unicidade 100%, validade 99,999%, consistência 100%) |
| Regras de validade | 12 no dicionário `REGRAS` (9 novas e próprias do Bank Marketing); 2 com violações |
| Modelo escolhido | **Random Forest** com 9 features: F1 = 0,444, ROC-AUC = 0,793, F1 em CV (5 folds) = 0,437 ± 0,007 |
| Minimização | Tirar idade, estado civil, `duration` e os 4 dados financeiros **não piorou** o F1 (0,436 com 15 colunas, 0,444 com 9) |
| Drift | PSI > 0,25 em `poutcome` (30% de deslocamento) derruba o F1 em 24% |
| Pedido ao comitê | **Aprovar com condições** (seção 4.6) |

Todos os números deste relatório saem de `python treinar.py`, com `random_state=42`. Cada execução fica em `experimentos/registro.jsonl`.

---

# Parte 1: Catálogo, classificação e qualidade

## 1.1 Papéis (passo 1)

| Papel | Quem | Responsabilidade |
|---|---|---|
| Proprietário dos dados | Diretoria de Marketing de Varejo | Define a finalidade, aprova o uso e responde pelo negócio |
| Curadora dos dados | **Mayara** | Mantém o catálogo, o dicionário, as regras de qualidade e o log de incidentes |
| Encarregado (DPO) | DPO do banco | Canal com os titulares e a ANPD; aprova o RIPD e a LIA |
| Controlador (no caso real) | O banco | Toma as decisões sobre o tratamento (LGPD, art. 5, VI) |

## 1.2 Ficha de proveniência

- **Origem.** Um banco de varejo português, não identificado, coletou os dados em campanhas de **telemarketing** (17 campanhas) entre **maio de 2008 e novembro de 2010**. Os registros vêm do sistema interno do banco e do CRM. Os pesquisadores Moro, Cortez e Rita (2014) organizaram a base e a doaram à UCI em 14/02/2012. O OpenML redistribui a mesma base com o id 1461.
- **Finalidade original.** Vender depósitos a prazo por telefone. Depois, os dados foram publicados para pesquisa sobre como prever o sucesso dessas campanhas.
  **O uso em ML é compatível (LGPD, art. 6, I)?** Sim, se a finalidade for a mesma família de uso: decidir **para quem ligar primeiro** na oferta de um produto do próprio banco. Isso atende à expectativa legítima de quem já é cliente e já recebe ofertas. **Não é compatível** usar o mesmo modelo para conceder crédito, definir preço ou negar serviço. Essa seria uma finalidade nova, que exige nova base legal e nova avaliação.
- **Licença.** **CC BY 4.0**, que permite uso educacional e comercial com citação da fonte (Moro et al., 2014; DOI 10.24432/C5K306).
- **Transformações prévias.** Sim, e estão documentadas pelos autores:
  1. o banco anonimizou a base antes de publicar (não há nome, documento, telefone nem id);
  2. ausentes foram gravados como a categoria `"unknown"`;
  3. `pdays = -1` foi usado para "nunca contatado";
  4. o **ano foi retirado** (só existem dia e mês);
  5. existem outras versões: `bank.csv` (amostra de 10%) e `bank-additional-full.csv` (41.188 linhas, com 5 indicadores macroeconômicos);
  6. o OpenML renomeia as colunas para `V1..V16` e o alvo para `Class` (1 = não, 2 = sim). O app desfaz essa troca na etapa de normalização.
- **Dados pessoais.** Nenhuma coluna identifica alguém sozinha. Mas **combinadas, permitem reidentificar**:
  - idade + profissão + estado civil + escolaridade formam 998 combinações únicas (k = 1), e 3.956 linhas ficam em grupos com menos de 5 pessoas;
  - somando o saldo, **81% das linhas ficam únicas**.

  Por isso a base é tratada como **dado pessoal**, não como dado anonimizado (art. 5, III e art. 12).
- **Atualidade.** Os dados são de 2008–2010, período da crise financeira, com juros altos no início e em queda depois. Essa distribuição **já não representa clientes de hoje nem o mercado brasileiro**. Serve para estudo; para produção, o modelo precisaria ser retreinado com dados recentes.
- **Responsáveis.** No mundo real, o banco (controlador) e o seu DPO respondem pelos pedidos de titulares. Neste projeto, a curadora (Mayara) responde por dúvidas e correções do catálogo e encaminha ao DPO os pedidos de titulares.

## 1.3 Dicionário de dados e classificação (passo 2)

O dicionário completo, com justificativas, está no app (aba Catálogo, exportável em .csv), no `README.md` e em `resultados/dicionario_dados.csv`. Resumo:

| Coluna | Descrição | Sugerida | **Final** | Justificativa |
|---|---|---|---|---|
| age | idade | Pessoal sensível | **Pessoal** + protegido | art. 5, I. Idade **não** está no rol do art. 5, II. Marcada como atributo protegido (não discriminação, art. 6, IX) |
| job | profissão | Pessoal | **Pessoal** | art. 5, I; quase-identificador |
| marital | estado civil | Pessoal sensível | **Pessoal** + protegido | art. 5, I; estado civil não é dado sensível. Diferente do German Credit, aqui não mistura sexo |
| education | escolaridade | Pessoal | **Pessoal** | art. 5, I; quase-identificador |
| default, housing, loan | inadimplência e financiamentos | Pessoal | **Pessoal** | art. 5, I + sigilo bancário (LC 105/2001): acesso restrito |
| balance | saldo médio (€) | Pessoal | **Pessoal** | idem; quase contínuo, eleva muito o risco de reidentificação |
| contact | tipo de canal | Identificador | **Pessoal** | guarda só o **tipo** (celular/fixo), não o número de telefone |
| day, month | data do último contato | Interno | **Pessoal** | é um registro de interação **com uma pessoa**, não uma informação interna do banco |
| duration | duração da ligação | Interno | **Pessoal** | idem. **Vazamento de alvo**: só existe depois da ligação |
| campaign, pdays, previous, poutcome | histórico de contatos | Interno | **Pessoal** | histórico de interação com o titular |
| y | aderiu? | Pessoal | **Pessoal** | decisão do titular; é o alvo, não entra como feature |

**O que mudou em relação à sugestão (10 colunas).** Idade e estado civil desceram de "Pessoal sensível" para "Pessoal". A sugestão os marcava como sensíveis, mas o art. 5, II é uma **lista fechada**: origem racial ou étnica, convicção religiosa, opinião política, filiação a sindicato ou organização religiosa, filosófica ou política, saúde, vida sexual, dado genético e biométrico. Idade e estado civil não estão nela.

Para não perder a proteção, criei o campo **atributo protegido**, ligado ao princípio de não discriminação (art. 6, IX). A barra lateral tem uma política extra que bloqueia esses atributos. `contact` saiu de "Identificador" e as colunas de campanha saíram de "Interno": todas dizem respeito a uma pessoa identificável, então são dados pessoais.

**Consequência para a política de bloqueio.** Nesta base **nenhuma** coluna é "Pessoal sensível" nem "Identificador". Por isso a política obrigatória, sozinha, não remove nada (ver 2.4). A minimização precisa vir da análise de necessidade.

## 1.4 Dimensões de qualidade e índice (passo 3)

| Dimensão | Valor | Leitura |
|---|---|---|
| Completude | **97,9%** | `"unknown"` conta como ausente: `contact` 28,8%, `education` 4,1%, `job` 0,6%. O `unknown` de `poutcome` (81,7%) é **estrutural**: o cliente nunca foi contatado antes, então a informação não se aplica. Por isso fica fora da conta. Se fosse incluído, a completude cairia para 93,2% e o índice para 98,3% |
| Unicidade | **100%** | 0 linhas duplicadas |
| Validade | **99,999%** | média das 12 regras; 6 violações no total |
| Consistência | **100%** | nenhuma variante de escrita (ex.: "Married" e " married") |
| **Índice geral** | **99,5%** | média simples das 4 dimensões |

**Interpretação.** A qualidade é **suficiente para o uso pretendido**. O índice alto, porém, não conta a história toda:

- o ponto fraco é a completude de `contact` (29% sem informação, quase tudo em maio–junho de 2008, no início da coleta);
- a dimensão que mais importa para ML nem aparece no índice: o **vazamento de alvo** em `duration`.

## 1.5 Regras de validade (passo 4)

Regras acrescentadas ao dicionário `REGRAS` em `governanca.py`. As marcadas com ★ são novas e próprias do Bank Marketing:

| Regra | Violações |
|---|---|
| idade entre 18 e 100 | 0 |
| dia do contato entre 1 e 31 | 0 |
| mês pertence a jan..dec | 0 |
| ★ a data existe (não há 31/abr nem 30/fev) | 0 |
| ★ `campaign >= 1` (o próprio último contato conta) | 0 |
| ★ `duration >= 0` | 0 |
| ★ `pdays = -1` **ou** `pdays >= 1` | 0 |
| ★ `pdays = -1` **se e somente se** `previous = 0` | 0 |
| ★ `poutcome = unknown` **se e somente se** nunca contatado | **5** |
| ★ saldo entre -10.000 € e 150.000 € | 0 |
| ★ `previous <= 100` (plausibilidade) | **1** |
| ★ alvo `y` em {yes, no} | 0 |

## 1.6 Problemas encontrados e decisões (passo 5)

Registrados em `logs/incidentes_qualidade.csv` (também editável no app):

| Problema | Linhas | Decisão |
|---|---|---|
| `poutcome = unknown` com `pdays`/`previous` preenchidos (inconsistência entre colunas) | 5 | Manter (0,01%); abrir chamado à fonte; a regra passa a barrar novas cargas |
| `previous = 275` (plausibilidade) | 1 | Manter (árvores são robustas a valores extremos); verificar na fonte |
| `contact = unknown` | 13.020 (28,8%) | Manter `unknown` como categoria; **não imputar** (seria inventar dado pessoal) |
| `education = unknown` | 1.857 (4,1%) | Idem |
| `job = unknown` | 288 (0,6%) | Idem |
| `poutcome = unknown` estrutural | 36.959 | Não é erro: documentado e excluído da completude |
| `pdays = -1` como sentinela | 36.954 | Documentado; o cálculo do PSI foi corrigido para manter o -1 em uma faixa própria |
| `duration` vaza o alvo | todas | **Removida** das features |
| Sem o ano da data | todas | Limitação registrada: não dá para separar treino e teste no tempo |
| Duplicatas | 0 | Nada a fazer |

---

# Parte 2: Modelos, reprodutibilidade e monitoramento

## 2.1 Configuração

- **Mesmo pipeline para todos:** `StandardScaler` nas numéricas e `OneHotEncoder(handle_unknown="ignore")` nas categóricas.
- **Divisão:** 70/30 estratificada, `random_state=42`. Treino com 31.647 linhas, teste com 13.564.
- **Desbalanceamento:** `class_weight="balanced"` em LR, Árvore e RF. O k-NN e o Gradient Boosting do sklearn não têm esse parâmetro.
- **Métricas:** acurácia, precisão, recall, F1, ROC-AUC e F1 em validação cruzada estratificada de 5 folds (no treino).

## 2.2 Comparação dos modelos (conjunto final, 9 features)

| Modelo | Acurácia | Precisão | Recall | **F1** | ROC-AUC | F1 CV (5) |
|---|---|---|---|---|---|---|
| Regressão Logística (baseline interpretável) | 0,773 | 0,278 | 0,588 | 0,378 | 0,757 | 0,374 ± 0,007 |
| Árvore de Decisão | 0,882 | 0,495 | 0,362 | 0,418 | 0,717 | 0,402 ± 0,009 |
| **Random Forest** | 0,815 | 0,342 | **0,631** | **0,444** | **0,793** | **0,437 ± 0,007** |
| k-NN (k = 15) | 0,880 | 0,469 | 0,225 | 0,304 | 0,723 | 0,283 ± 0,020 |
| Gradient Boosting (opcional) | **0,897** | **0,696** | 0,207 | 0,319 | 0,785 | 0,296 ± 0,023 |
| *Baseline: sempre "não"* | *0,883* | *0* | *0* | *0* | *0,500* | – |

**Escolha: Random Forest.** Tem o maior F1 e o maior ROC-AUC, e o F1 em CV é estável (desvio de 0,007), o que indica que o resultado não depende da divisão. Ela encontra 63% de quem adere. A Regressão Logística fica como referência interpretável.

## 2.3 Por que a acurácia engana com classes desbalanceadas

Só 11,7% dos clientes aderem. Um "modelo" que responde **sempre "não"** acerta **88,3%** e não encontra nenhum cliente, ou seja, é inútil para a campanha.

Os números mostram o efeito:

- o Gradient Boosting tem a **maior acurácia** (0,897), mas só encontra 21% de quem adere (recall 0,207);
- treinando **sem** `class_weight`, a Random Forest sobe para 0,896 de acurácia, mas o recall cai de 0,63 para **0,18** e o F1 de 0,44 para **0,29**.

A acurácia mede principalmente a classe majoritária. Para este negócio o que importa é **achar quem adere sem ligar para todo mundo**. Por isso uso F1 (equilíbrio entre precisão e recall) e ROC-AUC (qualidade da ordenação, que é exatamente o uso da lista de priorização).

## 2.4 Minimização × utilidade (LGPD, art. 6, III)

| Cenário | Nº features | F1 (RF) | AUC (RF) | F1 (LR) |
|---|---|---|---|---|
| A. Sem política, todas as colunas (com `duration`) | 16 | 0,556 | 0,923 | 0,551 |
| B. Política de bloqueio ligada | 16 | 0,556 | 0,923 | 0,551 |
| C. B + remove `duration` (vazamento) | 15 | 0,436 | 0,795 | 0,375 |
| D. C + bloqueia protegidos (idade, estado civil) | 13 | 0,418 | 0,792 | 0,375 |
| **E. D + remove financeiros (balance, default, housing, loan)** | **9** | **0,444** | **0,793** | 0,378 |
| F. D + remove `day` | 12 | 0,416 | 0,787 | 0,376 |

Leitura:

1. **A = B.** A política obrigatória não muda nada, porque nenhuma coluna é sensível ou identificador. **Bloqueio por rótulo não substitui a análise de necessidade.**
2. **A → C.** O F1 "cai" de 0,556 para 0,436, mas a queda é ilusória. `duration` só é conhecida **depois** que a ligação termina, então o cenário A responde algo que já aconteceu. **Não dá para usá-la** para escolher para quem ligar.
3. **C → E.** Tirar idade, estado civil e as 4 colunas financeiras (sob sigilo bancário) **deixa o F1 praticamente igual, até um pouco maior** (0,436 → 0,444), com o AUC quase igual (0,795 → 0,793). Essas 6 colunas **não são necessárias** e não justificam o risco.
4. **Ablação** (tirar uma coluna por vez do cenário C, Random Forest):

   | Coluna removida | ΔF1 |
   |---|---|
   | month | **−0,048** |
   | age | −0,011 |
   | day | −0,011 |
   | poutcome | −0,009 |
   | housing | −0,006 |
   | demais (loan, education, previous, pdays, default, balance, marital, campaign, contact, job) | entre −0,002 e +0,010 |

   O desvio da validação cruzada é cerca de 0,01. Quase todas as colunas ficam **dentro do ruído**. Só `month` (que capta a época e a estratégia da campanha) se destaca. Os dados financeiros têm ΔF1 ≈ 0.

**Decisão:** usar o **cenário E** (9 colunas: `job, education, contact, day, month, campaign, pdays, previous, poutcome`). São basicamente dados de **histórico de campanha**, que o banco gera ao fazer marketing. É o conjunto mais compatível com a finalidade e com a expectativa do cliente.

**Atenção: remover a coluna não remove o efeito.** Mesmo sem `age`, o modelo seleciona **66%** dos clientes com 60+ anos e **45%** dos com menos de 25, contra 16% dos de 40–59. As profissões "retired" e "student" fazem o papel da idade. Isso reflete a taxa real de adesão (34% e 26% nesses grupos), mas exige cuidado: não se pode **pressionar idosos com ligações** (CDC, art. 39, IV). Por isso uma das condições de aprovação é monitorar a taxa de seleção por faixa etária e limitar os contatos.

## 2.5 Reprodutibilidade e registro de experimentos

Cada treino grava um `.json` em `experimentos/runs/` e uma linha em `experimentos/registro.jsonl` com:

- `run_id` e data/hora UTC;
- seed (42), `test_size` e parâmetros completos do modelo;
- **SHA-256 dos dados** e **hash dos índices de treino e de teste**, que provam que todos os modelos usaram a mesma divisão;
- features usadas, colunas removidas com o motivo, métricas;
- versões de Python, scikit-learn, pandas e numpy.

O registro é exportado para **CSV e Parquet** em `experimentos/export/vAAAAMMDD-HHMMSS/` (pasta versionada). SHA-256 do arquivo de origem: `b44507c26634736d4a0619ec2d7c4b6ff56a2c63cbeb5176d3134e7b25e416f0`.

## 2.6 Monitoramento (drift / PSI)

PSI = Σ (aᵢ − eᵢ)·ln(aᵢ/eᵢ), com faixas definidas pelos quantis do treino (ou pelas categorias, nas colunas categóricas). Entre treino e teste reais, todos os PSIs ficaram abaixo de 0,002, ou seja, estáveis.

Simulação de deslocamento no teste (Random Forest final, F1 de referência 0,444):

| Variável deslocada | Intensidade | PSI | Status | F1 "produção" | Queda de F1 |
|---|---|---|---|---|---|
| contact | 10% migra | 0,090 | estável | 0,433 | 2,4% |
| day | +0,1 desvio | 0,104 | atenção | 0,436 | 1,8% |
| month | 5% migra | 0,114 | atenção | 0,424 | 4,5% |
| poutcome | 10% migra | 0,137 | atenção | 0,398 | **10,4%** |
| job | 30% migra | 1,277 | significativa | 0,443 | 0,3% |
| month | 30% migra | 1,352 | significativa | 0,352 | **20,7%** |
| poutcome | 30% migra | 0,789 | significativa | 0,336 | **24,3%** |
| pdays | +1 desvio | 9,135 | significativa | 0,330 | **25,7%** |

O que se aprende:

- **PSI alto não significa sempre F1 baixo, e o contrário também vale.** `job` com PSI 1,28 quase não afeta o F1, enquanto `poutcome` com PSI de só 0,137 já derruba o F1 em 10%. O PSI mede a mudança **nos dados**, não o impacto **no modelo**. Por isso a política acompanha os dois.
- **Valores sentinela.** Na primeira versão, o PSI de `pdays` dava 0,05 ("estável") com o F1 caindo 26%. O cálculo juntava o −1 com outras faixas. Corrigi para o −1 ficar numa faixa própria. Hoje o PSI é 9,1. Fica a lição de que colunas com sentinela precisam de cuidado no monitoramento.

**Política de monitoramento proposta:**

| Item | Regra |
|---|---|
| Frequência | PSI de todas as features **mensal** e a cada nova campanha. F1, precisão e recall reais no fim de cada campanha, quando os resultados chegam |
| Limiares | PSI < 0,10 estável; 0,10–0,25 atenção; > 0,25 mudança significativa; queda de F1 > 10% em relação ao Model Card |
| Quem é avisado | Atenção → curadora (Mayara). Mudança significativa ou queda de F1 → proprietário (Marketing de Varejo), DPO e comitê |
| O que acontece | Atenção: investigar a causa em até 15 dias. Significativa: retreinar com dados recentes e submeter de novo ao comitê. Queda de F1 > 20%: **suspender** o modelo e voltar à fila padrão (sem score) |
| Também monitorar | Taxa de seleção por faixa etária e estado civil (justiça) e nº de contatos por cliente |

---

# Parte 3: App Streamlit

**Arquivos:** `app.py` (interface), `governanca.py` (lógica), `treinar.py` (experimentos), `requirements.txt`, `README.md` (com o dicionário de dados).

**Barra lateral:**

- escolha do dataset (Bank Marketing via OpenML ou cópia local, ou envio de CSV);
- tamanho da amostra;
- política que bloqueia "Pessoal sensível" e "Identificador", e política extra que bloqueia atributos protegidos;
- remoção manual de colunas;
- modelos, `class_weight`, proporção de teste e validação cruzada.

**Topo:** fonte, licença, versão e origem da carga.

| Aba | O que tem |
|---|---|
| Catálogo & Metadados | Proprietário, curador e DPO; ficha de proveniência; **dicionário editável** (a classificação alimenta a política); exportação .csv; **glossário de negócio**; **matriz de acesso**; métricas de risco de reidentificação |
| Qualidade de Dados | 4 dimensões e índice; completude por coluna; tabela das `REGRAS`; qualidade por coluna; linhas que violam cada regra; **log de incidentes** editável e salvo em CSV |
| Linhagem & Versionamento | Diagrama fonte → carga → normalização → amostra → qualidade → minimização → divisão → pipeline → modelos → registro; hashes; botão para registrar experimentos; **export CSV/Parquet em pasta versionada** |
| Comparação de Modelos | Tabela de métricas com a baseline "sempre não"; barras agrupadas; curvas ROC; features usadas e removidas; **ablação por coluna** (minimização × utilidade) |
| Monitoramento (drift) | Deslocamento simulado de qualquer variável; PSI por feature com limiares; F1 em "produção"; alertas; política de monitoramento |
| Model Card & Políticas | Base legal, retenção, acesso, parecer do comitê com condições, **checklist de governança** (15 itens), Model Card gerado e baixável em .md |

**Personalizações obrigatórias atendidas:**

- [x] regras de validade próprias;
- [x] glossário;
- [x] matriz de acesso;
- [x] log de incidentes;
- [x] export CSV/Parquet versionado;
- [x] README com o dicionário de dados.

**Publicação no Streamlit Community Cloud** (é preciso fazer com a sua conta):

1. Crie um repositório no GitHub e suba a pasta `lab_bank_marketing` inteira, incluindo `data/bank-full.csv` (3,7 MB).
2. Acesse share.streamlit.io, entre com o GitHub e clique em **Create app**.
3. Escolha o repositório, a branch `main` e o arquivo `app.py`. Clique em **Deploy**.
4. Coloque o link do app no README e na apresentação.

---

# Parte 4: Apresentação ao comitê (15 min)

Roteiro, com o tempo de cada bloco:

### 4.1 Finalidade (1,5 min)
- **Quem usa:** gestores de campanha do Marketing de Varejo.
- **Para qual decisão:** **em que ordem ligar** para os clientes na oferta de depósito a prazo. O modelo não decide se o cliente recebe o produto. Ele só ordena a fila.
- **Ganho:** com 11,7% de adesão, ligar para todo mundo é caro e incomoda o cliente. O modelo encontra 63% de quem adere.
- **Base legal:** **legítimo interesse** (art. 7, IX e art. 10, I: promoção das atividades do controlador), com:
  - teste de balanceamento (LIA);
  - só os dados estritamente necessários (art. 10, §1);
  - transparência (art. 10, §2);
  - direito de oposição/opt-out (art. 18, §2), respeitando a lista "Não Me Perturbe" da autorregulação bancária.

  Alternativa: consentimento específico para ofertas (art. 7, I). Neste laboratório o uso é acadêmico, com dado público sob CC BY 4.0 (art. 7, IV e §§3–4).

### 4.2 Catálogo e proveniência (2 min)
- Banco português, telemarketing de 2008–2010, publicado por Moro et al. (2014) na UCI, licença CC BY 4.0.
- Transformações prévias: anonimização, `unknown`, `pdays = -1`, sem o ano.
- **O que mudou na classificação:** 10 colunas mudaram em relação à sugestão.
  - idade e estado civil saíram de "sensível", porque o art. 5, II é uma lista fechada, mas viraram **atributos protegidos**;
  - `contact` deixou de ser "Identificador", porque guarda o tipo de canal e não o número;
  - os dados de campanha passaram de "Interno" para "Pessoal".
- **Risco de reidentificação:** 81% das linhas ficam únicas com idade, profissão, estado civil, escolaridade e saldo.

### 4.3 Qualidade (1,5 min)
- Índice de **99,5%**; 12 regras (9 novas).
- Problemas: 5 inconsistências em `poutcome`, 1 valor extremo em `previous`, 29% de `unknown` em `contact`, `duration` com vazamento.
- Decisões: manter `unknown` como categoria, registrar no log de incidentes, remover `duration`.

### 4.4 Demo do app (até 5 min, cronometrar)
1. **Comparação:** a Random Forest tem F1 0,444 e a baseline "sempre não" tem 88% de acurácia com F1 zero.
2. **Linhagem:** mostrar o diagrama e os hashes, e registrar um experimento.
3. **Minimização:** desmarcar `duration` da remoção manual (F1 sobe para 0,556 por causa do vazamento). Depois religar e devolver as colunas financeiras (F1 fica igual), para mostrar que não são necessárias.
4. **Drift:** deslocar `poutcome` em 30%. O PSI passa de 0,25, o F1 cai 24% e aparece o alerta.

### 4.5 Políticas (2,5 min)
- **Acesso:** matriz por classificação. O ambiente de ML **nunca** recebe identificadores, que ficam no CRM. Dados pessoais só são lidos pela equipe do projeto. A exclusão de dados pessoais precisa de aprovação do DPO.
- **Retenção (art. 15 e 16):**
  - histórico de contato e campanha: enquanto durar o relacionamento e até **24 meses** depois da última campanha; em seguida, anonimizar ou eliminar. Os 24 meses vêm dos dados: 99% dos recontatos acontecem em até 531 dias (cerca de 18 meses);
  - lista de opt-out: mantida com o mínimo necessário para não ligar de novo;
  - cópia do laboratório: apagada no fim da disciplina;
  - registro de experimentos e Model Card: guardados 5 anos para prestação de contas (art. 6, X).
- **Monitoramento:** PSI mensal (0,10 / 0,25), F1 por campanha (queda > 10% gera alerta, > 20% suspende), taxa de seleção por faixa etária. Responsáveis: curadora, proprietário e DPO.
- **RIPD (art. 5, XVII e art. 38):**
  - descrição do tratamento;
  - necessidade e proporcionalidade (resultado da minimização);
  - riscos: reidentificação, discriminação etária por proxy, contato excessivo (alguns clientes receberam até 63 ligações numa campanha, e com mais de 10 ligações a adesão cai para 3,9%);
  - medidas: minimização, controle de acesso, limite de contatos, opt-out, monitoramento.

### 4.6 Pedido de aprovação (1 min)

**Aprovar com condições:**

1. Usar **somente** para ordenar a fila de ligações da oferta de depósito, nunca para crédito, preço ou limite.
2. Usar só as 9 features aprovadas: **sem** `duration`, idade, estado civil e dados financeiros.
3. Aplicar o opt-out e a lista "Não Me Perturbe" **antes** do score.
4. Limitar a **5 contatos por cliente por campanha**.
5. Monitorar PSI mensal, F1 por campanha e taxa de seleção por faixa etária, com os limiares da seção 2.6.
6. Ter RIPD e LIA aprovados pelo DPO antes de usar dados reais.
7. **Retreinar com dados recentes e brasileiros** antes de produção, porque a base é de 2008–2010.
8. Nova revisão do comitê em 6 meses.

---

# Referências

- Moro, S., Cortez, P., Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems, 62, 22–31.
- UCI Machine Learning Repository: Bank Marketing (id 222), DOI 10.24432/C5K306, licença CC BY 4.0.
- Brasil. Lei 13.709/2018 (LGPD). Lei Complementar 105/2001 (sigilo bancário). Lei 8.078/1990 (CDC).
- DAMA International. *DAMA-DMBOK: Data Management Body of Knowledge*, 2ª ed.
