# Classificador de Imagens: Gatos vs Cachorros 🐱🐶
## Descrição do Projeto
Este projeto consiste na criação de um classificador de imagens capaz de distinguir gatos e cachorros. O objetivo principal é aprender o pipeline completo de pré-processamento, treinamento e avaliação de modelos de Machine Learning usando Python.


## O classificador utiliza:
- **Python como linguagem principal**
- **numpy**
- **PIL (Pillow)**
- **scikit-learn**
- **matplotlib**
- **SVM (Support Vector Machine) com kernel RBF para classificação**

## Estrutura das pastas
```bash
image-classifier/
│
├── data/                # Contém imagens de treino e teste
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   └── test/
│       ├── cats/
│       └── dogs/
│
├── src/                 # Código fonte do projeto
│   ├── preprocess.py    # Função para carregar e processar imagens
│   └── train.py         # Treina e avalia o modelo SVM
│
├── README.md            # Este arquivo
└── requirements.txt     # Bibliotecas necessárias
```

## Como rodar o projeto

**1. Clone o repositório:**

```bash
  git clone <seu-repositorio>
cd image-classifier
```
**2. Instale as dependências**
```bash
  pip install -r requirements.txt
```   
**3. Coloque o dataset de Cats vs Dogs na pasta data/ conforme a estrutura acima.**
- Você pode baixar do Kaggle:  [Cats vs Dogs](https://www.kaggle.com/datasets/shaunthesheep/microsoft-catsvsdogs-dataset/data")


**4. Execute o script de treino**
```bash
  python src/train.py
```   
## Pré-processamento
- **As imagens são redimensionadas para 128x128 pixels e convertidas para RGB.**
- **Cada imagem é transformada em vetor 1D para ser processada pelo SVM.**
- **Arquivos corrompidos ou inválidos são ignorados.**

## Treinamento
- **O modelo usado é um SVM com kernel RBF**
- **Foram utilizados 1600 imagens de treino e 400 de teste.**

## Resultados
- **Acurácia no teste: ~63%**
- **Matriz de confusão:**

``` lua
[[129  71]
 [ 76 124]]

```

## Licença
Este projeto foi desenvolvido para fins educativos e de aprendizado pessoal.
