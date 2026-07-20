import os
from google.colab import userdata


os.environ["KAGGLE_API_TOKEN"] = userdata.get('KAGGLE_API_TOKEN')


!kaggle datasets download -d fareselmenshawii/crowdhuman-dataset
!unzip -q crowdhuman-dataset.zip -d /content/drive/MyDrive/Sentinel/datasets/Category\ A/crowdhuman