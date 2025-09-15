# Pré-processamento de imagens

import os  # Para manipulação de pastas e arquivos
import numpy as np  # Para manipulação de arrays/matrizes
from PIL import Image  # Biblioteca para abrir e manipular imagens


# Função para carregar imagens e transformar em vetores

def load_images(folder, size=(128, 128)):
    X = []  # Lista que vai armazenar os dados das imagens (vetores)
    y = []  # Lista que vai armazenar as classes (0 = gato, 1 = cachorro)

    # Loop pelas classes ('cats' e 'dogs')
    for label, cls in enumerate(['cats', 'dogs']):
        cls_folder = os.path.join(folder, cls)  # Caminho completo da pasta da classe
        for file in os.listdir(cls_folder):  # Loop por todos os arquivos da pasta
            try:
                # Abre a imagem, converte para RGB (3 canais) e redimensiona para 128x128
                img = Image.open(os.path.join(cls_folder, file)).convert("RGB")
                img = img.resize(size)

                # Transforma a imagem em vetor 1D e adiciona à lista X
                X.append(np.array(img).flatten())

                # Adiciona o label correspondente (0 = gato, 1 = cachorro)
                y.append(label)
            except:
                pass  # Ignora arquivos corrompidos ou que não são imagens

    # Converte listas X e y em arrays do NumPy, que são mais eficientes
    return np.array(X), np.array(y)

# Testando a função com o conjunto de treino
X_train, y_train = load_images('../data/train')  # Caminho para a pasta de treino
print('Treino:', X_train.shape, y_train.shape)  # Mostra tamanho do conjunto de treino
