# Importa a biblioteca 'kagglehub', que permite baixar datasets diretamente do Kaggle
import kagglehub

# Baixa a versão mais recente do dataset "Cats vs Dogs"
path = kagglehub.dataset_download('shaunthesheep/microsoft-catsvsdogs-dataset')

# Mostra no terminal o caminho local onde o dataset foi salvo
print('Path to dataset files:', path)
