# MLP em C++ — Perceptron Multicamadas

Implementação de uma rede neural Perceptron Multicamadas (MLP) em C++, com treinamento via backpropagation, função de ativação Leaky ReLU e suporte a salvar/carregar a rede treinada em arquivo binário.

Este projeto foi desenvolvido como um exercício de estudo sobre o funcionamento interno de redes neurais — desde a propagação direta (forward pass) até o cálculo de gradientes e a atualização de pesos no backpropagation — implementando cada componente do zero, sem o uso de bibliotecas de machine learning.

## Estrutura do projeto

```
.
├── NeuronioMCP.hpp / .cpp   # Neurônio individual (pesos, viés, ativação, backprop, serialização)
├── Camada.hpp / .cpp        # Camada de neurônios (Oculta e Saída)
├── MLP.hpp / .cpp           # Rede MLP completa (múltiplas camadas)
├── main.cpp                 # Leitura de dados, configuração da rede, treinamento e menu interativo
├── entradas.in              # Arquivo de entradas de treino
└── saidas.out               # Arquivo de saídas esperadas
```

## Arquitetura

- **NeuronioMCP**: cada neurônio possui um vetor de pesos e um viés, inicializados aleatoriamente entre -1 e 1. A função de ativação utilizada é a **Leaky ReLU**:
  - `f(x) = x`, se `x > 0`
  - `f(x) = 0.01 * x`, se `x <= 0`

- **Camada**: classe base abstrata com duas especializações:
  - `CamadaOculta`: calcula o delta de erro propagando-o a partir da camada seguinte.
  - `CamadaSaida`: calcula o delta de erro diretamente a partir da diferença entre saída real e esperada.

- **MLP**: encapsula uma sequência de camadas. Recebe um vetor com o número de neurônios de cada camada (a última é sempre a camada de saída) e o tamanho da entrada.

- **Treinamento**: backpropagation com taxa de aprendizagem fixa de `0.01`, com número de épocas definido pelo usuário.

## Formato dos arquivos de entrada/saída

Ambos os arquivos seguem o formato:

```
<linhas> <colunas>
v11 v12 ... v1c
v21 v22 ... v2c
...
```

### Exemplo (`entradas.in` — problema XOR)

```
4 2
0 0
0 1
1 0
1 1
```

### Exemplo (`saidas.out`)

```
4 1
0
1
1
0
```

> **Dica**: para datasets externos (ex.: UCI Machine Learning Repository, Kaggle), normalize os valores para a faixa entre 0 e 1 antes de converter para esse formato, já que a rede não faz normalização automática.

## Compilação

```bash
g++ -std=c++17 -O2 main.cpp MLP.cpp Camada.cpp NeuronioMCP.cpp -o a.out
```

## Execução

```bash
./a.out entradas.in saidas.out
```

### Fluxo do programa

1. Lê os arquivos de entrada e saída esperada informados como argumentos.
2. Pergunta se o usuário deseja **carregar uma rede já treinada** a partir de um arquivo `.bin`.
   - Se sim, carrega a rede salva (arquitetura e pesos são restaurados automaticamente).
   - Se não, solicita interativamente a arquitetura da rede (número de camadas e neurônios por camada) e o número de épocas, e então treina a rede do zero.
3. Exibe um **menu interativo** com as opções:
   - **1. Avaliar dataset de treino** — mostra a saída da rede para cada entrada do dataset.
   - **2. Avaliar uma nova entrada** — solicita valores via terminal e exibe a saída prevista.
   - **3. Salvar rede em arquivo** — grava os pesos e a arquitetura da rede em um arquivo binário (`.bin`).
   - **4. Sair** — encerra o programa.

### Exemplo de uso

```
Deseja carregar uma rede ja treinada? (s/n): n
Quantidade de camadas (incluindo a de saida): 2
Informe a quantidade de neuronios para cada uma das 2 camadas:
  Camada oculta 1: 4
  Camada de saida: 1
Numero de epocas de treinamento: 5000

Treinando rede...
  Epoca 500/5000
  ...
  Epoca 5000/5000
Treinamento concluido. Erro quadratico medio final: 3.01e-10

===== MLP - Menu =====
1. Avaliar dataset de treino
2. Avaliar uma nova entrada
3. Salvar rede em arquivo
4. Sair
Escolha uma opcao: 1

--- Saidas da rede para o dataset de treino ---
0.00 0.00 -> 0.0000
0.00 1.00 -> 1.0000
1.00 0.00 -> 1.0000
1.00 1.00 -> 0.0000
```

## Persistência da rede (arquivo binário)

A rede pode ser salva em um arquivo `.bin` contendo a arquitetura (número de camadas e neurônios por camada) e os pesos/viés de cada neurônio. Esse arquivo pode ser carregado posteriormente, restaurando a rede exatamente como estava — sem necessidade de retreinar.

Formato interno do arquivo:

```
size_t  n_camadas
para cada camada:
    size_t  n_neuronios
    size_t  n_pesos_por_neuronio
    para cada neurônio:
        size_t  n_pesos
        double  pesos[n_pesos]
        double  vies
```

## Observações

- Os pesos são inicializados aleatoriamente a cada novo treinamento (`srand(time(nullptr))`), portanto os resultados podem variar entre execuções caso a rede não seja carregada de um arquivo.
- A taxa de aprendizagem (`0.01`) está definida em `NeuronioMCP::atualizar_pesos`.
- Não há validação de compatibilidade entre a arquitetura informada e o tamanho da entrada/saída do dataset; certifique-se de que a camada de saída tenha o mesmo número de neurônios que colunas em `saidas.out`.