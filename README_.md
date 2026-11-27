# Previsão de Renda com Machine Learning — Adult / Census Income

**Instituição:** Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP) — Câmpus Campinas  
**Curso:** Tecnologia em Análise e Desenvolvimento de Sistemas  
**Disciplina:** Introdução ao Aprendizado de Máquina (CMPINAM)  
**Professor:** Everton Meyer da Silva  
**Semestre:** 2º semestre de 2026  
**Integrantes:** **[NOME COMPLETO DO INTEGRANTE 1]** e **[NOME COMPLETO DO INTEGRANTE 2 — se houver]**

## 1. Problema e objetivo

O objetivo deste trabalho é desenvolver e comparar algoritmos de **classificação binária** para prever se um registro do conjunto *Adult / Census Income* pertence a uma das seguintes faixas de renda anual:

- **Classe 0:** renda menor ou igual a **US$ 50.000**.
- **Classe 1:** renda **superior a US$ 50.000**.

Os modelos aprendem padrões a partir de características do censo, como idade, escolaridade, ocupação, estado civil, ganhos de capital e horas trabalhadas por semana. O trabalho **não prevê o valor exato da renda** e tem finalidade exclusivamente educacional.

## 2. Base de dados

- **Fonte original:** [UCI Machine Learning Repository — Adult](https://archive.ics.uci.edu/dataset/2/adult).
- **Período dos dados:** Censo dos Estados Unidos de **1994**.
- **Licença:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Referência:** Becker, B.; Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5XW20](https://doi.org/10.24432/C5XW20).

| Conjunto | Arquivo | Registros | Classe 0 | Classe 1 |
|---|---|---:|---:|---:|
| Treinamento | `train.csv` | 32.561 | 24.720 | 7.841 |
| Teste final | `test.csv` | 16.281 | 12.435 | 3.846 |

A divisão **oficial de treino e teste (aproximadamente 67% / 33%)** foi preservada. O conjunto de teste não foi utilizado para selecionar o modelo ou ajustar seus parâmetros.

A base contém **12 atributos preditores na origem** e a variável-alvo `income_over_50k`. Para os experimentos, foram utilizados **10 atributos**; `race` e `sex` foram reservados para uma auditoria descritiva posterior, por serem atributos sensíveis.

## 3. Metodologia

### 3.1 Preparação dos dados

- Inspeção de tipos, distribuições, dados ausentes, registros repetidos e valores extremos (*outliers*).
- Tratamento de ausências em `workclass`, `occupation` e `native_country`.
- Manutenção de registros com atributos idênticos, pois a base não apresenta identificador único que permita provar que correspondem à mesma pessoa.
- Pré-processamento realizado com `Pipeline` e `ColumnTransformer` do Scikit-learn:
  - `SimpleImputer`: mediana para variáveis numéricas e moda para categóricas;
  - `StandardScaler`: padronização de variáveis numéricas;
  - `OneHotEncoder`: codificação das variáveis categóricas.

O pré-processamento foi **ajustado somente nas partes de treinamento** de cada etapa de validação, para reduzir o risco de vazamento de dados.

### 3.2 Análise exploratória (EDA)

Foram investigadas **nove perguntas** com estatísticas e visualizações (barras, histogramas, boxplots e mapa de calor). Entre os achados:

- Aproximadamente **75,9%** dos registros de treino pertencem à classe 0, evidenciando desbalanceamento.
- Escolaridade mais alta está **associada**, neste conjunto histórico, a uma maior proporção de registros com renda acima de US$ 50 mil.
- A faixa de **45–54 anos** e a jornada de **50–59 horas semanais** apresentaram proporções relativamente elevadas da classe 1.

Essas relações são **associações observadas**, e não evidências de causalidade.

### 3.3 Modelos e validação

Foram comparadas quatro abordagens iniciais:

1. **DummyClassifier:** baseline que prevê a classe majoritária.
2. **Regressão Logística:** modelo de classificação linear/probabilístico.
3. **Árvore de Decisão:** classificação por regras de divisão.
4. **Random Forest:** conjunto de múltiplas árvores de decisão.

Foi realizado, adicionalmente, um experimento com **Árvore de Decisão ajustada**, utilizando `GridSearchCV` e validação aninhada. É **o mesmo algoritmo** da Árvore de Decisão com outros hiperparâmetros, não uma quinta técnica distinta.

A comparação utilizou **validação cruzada estratificada com três dobras** somente sobre o conjunto de treinamento. Foram avaliadas **acurácia, precisão, recall, F1, ROC-AUC e PR-AUC**, sendo a **PR-AUC (`average_precision`)** a métrica principal de seleção, devido ao desbalanceamento da variável-alvo. Em caso de empate, o critério secundário foi F1.

## 4. Principais resultados

### 4.1 Comparação na validação cruzada (médias das três dobras)

| Modelo | Acurácia | Precisão | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (DummyClassifier) | 0,759 | 0,000 | 0,000 | 0,000 | 0,241 |
| Regressão Logística | 0,851 | 0,735 | **0,594** | 0,657 | 0,762 |
| Árvore de Decisão | 0,855 | 0,765 | 0,577 | 0,658 | 0,758 |
| **Random Forest** | **0,859** | **0,792** | 0,564 | **0,659** | **0,797** |
| Árvore de Decisão (ajustada) | 0,855 | 0,766 | 0,572 | 0,654 | 0,772 |

A **Random Forest** foi selecionada por obter a maior PR-AUC média de validação (**0,797**). A Regressão Logística apresentou maior *recall*, evidenciando que os modelos têm diferentes compromissos entre precisão e sensibilidade.

### 4.2 Avaliação final no teste oficial

| Métrica | Resultado |
|---|---:|
| **Acurácia** | **86,3%** |
| **Precisão (classe 1)** | **80,1%** |
| **Recall (classe 1)** | **55,7%** |
| **F1-score (classe 1)** | **0,657** |
| **ROC-AUC** | **0,912** |
| **PR-AUC / Average Precision** | **0,794** |

**Matriz de confusão:**

| Classe real / prevista | Prevista 0 | Prevista 1 |
|---|---:|---:|
| **Real 0** | 11.902 (verdadeiros negativos) | 533 (falsos positivos) |
| **Real 1** | 1.702 (falsos negativos) | 2.144 (verdadeiros positivos) |

O resultado indica **boa precisão nas previsões positivas**, mas o *recall* de **55,7%** mostra que muitos registros realmente positivos não foram identificados. O notebook também documenta uma **auditoria descritiva por grupos** usando as categorias históricas `race` e `sex`.

## 5. Estrutura sugerida do repositório

```text
Adult-Census-Income/
├── Adult_Census_Income_Projeto_Selecionar_Arquivos.ipynb
├── train.csv
├── test.csv
├── README.md
└── requirements.txt                # opcional, mas recomendado
```

Os arquivos CSV podem ser incluídos respeitando a licença de atribuição mencionada na seção 2. Se os nomes dos arquivos no repositório forem diferentes, ajuste esta estrutura para refletir os nomes reais.

## 6. Como executar o notebook

### Opção A — Google Colab

1. Abra o arquivo `.ipynb` no [Google Colab](https://colab.research.google.com/).
2. Execute as células **em ordem**.
3. Quando solicitado, **selecione `train.csv`** no computador.
4. Ao chegar à avaliação final, **selecione `test.csv`**.
5. Aguarde o treinamento, a validação cruzada e a geração das tabelas e gráficos.

### Opção B — Jupyter Notebook / VS Code (local)

1. Instale Python e um ambiente com `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `ipython` e `jupyterlab` (ou utilize o `requirements.txt`, se estiver disponível).
2. Abra o notebook em um ambiente local com interface gráfica e suporte a `tkinter`.
3. Execute as células em ordem; as janelas de seleção solicitarão `train.csv` e depois `test.csv`.

**Observação:** a versão deste notebook utiliza a função `localizar_csv()` para selecionar os arquivos manualmente. Por isso, **não é necessário editar caminhos absolutos**. Execute tudo desde o início para reproduzir a análise; validação cruzada e busca de hiperparâmetros podem demandar alguns minutos, dependendo do computador.

## 7. Limitações e trabalhos futuros

- A base representa um contexto histórico de **1994**; o limite de US$ 50 mil não foi corrigido pela inflação.
- As classes são desbalanceadas, e a acurácia isolada não mostra toda a capacidade de identificar a classe positiva.
- Há registros com perfis idênticos, inclusive perfis semelhantes entre treino e teste; sem identificadores únicos, não é possível determinar identidade individual.
- A retirada de `race` e `sex` do treinamento não elimina possíveis variáveis correlacionadas (*proxies*) nem garante equidade.
- Os resultados mostram associações estatísticas, não relações causais, e **não devem ser aplicados a decisões reais sobre pessoas**.

Como melhorias, seria possível avaliar outros limiares de classificação **usando somente validação**, estudar técnicas de balanceamento apropriadas e testar modelos em dados mais recentes.

## 8. Apresentação e entrega

A apresentação presencial resume a base, preparação, EDA, modelos, validação, resultados e limitações. Segundo o enunciado da disciplina, o repositório deve ser documentado e o Moodle deve receber um arquivo `.txt` com os **nomes completos dos integrantes** e o **link para este repositório**.
