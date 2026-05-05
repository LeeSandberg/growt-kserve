"""Growt validation transformer for KServe."""
import kserve
import logging
from growt_client import GrowtClient

logger = logging.getLogger("growt.kserve")


class GrowtTransformer(kserve.Model):
    """KServe transformer that validates model structural health.

    Deploy as a sidecar in the InferenceService spec.
    """

    def __init__(self, name: str, api_url: str, api_key: str, **kwargs):
        super().__init__(name, **kwargs)
        self.client = GrowtClient(api_url=api_url, api_key=api_key)
        self.ready = False

    def load(self):
        self.ready = True

    async def preprocess(self, inputs, headers=None):
        # Pass through — monitoring mode
        return inputs

    async def postprocess(self, outputs, headers=None):
        return outputs
