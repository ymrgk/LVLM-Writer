import os

from lvlm_writer_demo import choose_model, compare_images, list_models


class LVLMConnector:
    def __init__(self, base_url="http://localhost:1234/v1", model_id=None):
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get("LM_STUDIO_API_KEY", "")
        available = list_models(self.base_url, self.api_key)
        self.model_id = choose_model(available, requested=model_id)

    def verify(self, image_a, image_b):
        return compare_images(
            self.base_url, self.api_key, self.model_id, image_a, image_b
        )
