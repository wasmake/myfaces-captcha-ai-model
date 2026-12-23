import os
from mltu.configs import BaseModelConfigs

class ModelConfigs(BaseModelConfigs):
    def __init__(self):
        super().__init__()
        self.model_path = os.path.join("model")
        self.vocab = ""
        self.height = 81
        self.width = 290
        self.max_text_length = 6
        self.batch_size = 128
        self.learning_rate = 1e-3
        self.train_epochs = 12
