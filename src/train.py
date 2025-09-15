# Importações necessárias

from sklearn.svm import SVC                  # Para criar e treinar o modelo SVM
from sklearn.metrics import accuracy_score, confusion_matrix  # Para avaliar o modelo
from preprocess import load_images           # Função criada para carregar e processar imagens
import matplotlib.pyplot as plt              # Para visualizar as imagens com previsões
from PIL import Image                         # Para manipular imagens (reconstruir para mostrar)

# 1. Carregar dados
X_train, y_train = load_images('../data/train')  # Carrega imagens de treino
X_test, y_test = load_images('../data/test')     # Carrega imagens de teste

print('Treino:', X_train.shape, y_train.shape)   # Mostra o tamanho dos dados de treino
print('Teste:', X_test.shape, y_test.shape)      # Mostra o tamanho dos dados de teste

# 2. Treinar modelo SVM
clf = SVC(kernel='rbf', C=1)  # Cria o classificador SVM com kernel RBF (não-linear)
clf.fit(X_train, y_train)      # Treina o modelo com os dados de treino
print('Modelo treinado!')      # Confirma que o treino terminou

# 3. Avaliar modelo
y_pred = clf.predict(X_test)   # Faz previsões usando os dados de teste
acc = accuracy_score(y_test, y_pred)  # Calcula a acurácia do modelo
print(f'Acurácia no teste: {acc * 100:.2f}%')  # Mostra a acurácia em %
cm = confusion_matrix(y_test, y_pred)          # Cria a matriz de confusão
print('Matriz de confusão:\n', cm)            # Exibe a matriz de confusão

# 4. Visualizar algumas previsões
for i in range(5):  # Mostra 5 imagens do teste com suas previsões
    img_vector = X_test[i]                    # Seleciona o vetor da i-ésima imagem
    pred = clf.predict([img_vector])[0]       # Predição do modelo para essa imagem
    label = 'Cat' if pred == 0 else 'Dog'     # Converte o label numérico para texto

    # Reconstrói o vetor em imagem 128x128x3 para mostrar
    img = Image.fromarray(X_test[i].reshape(128, 128, 3))
    plt.imshow(img)          # Mostra a imagem
    plt.title(label)         # Adiciona o título com a previsão
    plt.show()               # Exibe a figura
