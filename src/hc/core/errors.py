"""Harness exceptions. Adapters translate vendor errors into these."""


class HarnessError(Exception):
    pass


class ProviderError(HarnessError):
    """The provider failed in a way that has no better class below."""


class ProviderUnavailable(ProviderError):
    """The server cannot be reached."""


class ProviderRateLimited(ProviderError):
    """Still rate limited after the transport's own retries."""


class HarnessBug(HarnessError):
    """The harness broke a rule, for example by sending an invalid request."""
