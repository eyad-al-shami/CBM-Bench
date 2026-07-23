import torch.nn as nn

def strip_identity(mod):
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.Identity):
            # Replace with an empty Sequential (a true no-op).
            setattr(mod, name, nn.Sequential())
        else:
            strip_identity(child)

def assign_rules_by_class(model, class_to_rule_factory):
    """
    class_to_rule_factory: dict like {nn.Identity: lambda: EpsilonRule(epsilon=0)}
    """
    for module in model.modules():
        for cls, rule_factory in class_to_rule_factory.items():
            if isinstance(module, cls):
                setattr(module, "rule", rule_factory())

class Extractor():
    # this is for concept probabilities extraction
    def __init__(self, model, model_name, target: str = "probs"):
        self.model = model
        self.model_name = model_name
        self.target = target


    def extract_probs(self, x, hard):
        if self.model_name.lower() == "vanilla_cbm":
            return self.model(x, validation=True)["c_prob"]
        elif self.model_name.lower() == "mcbm":
            c_prob = self.model(x, validation=True)["c_prob"]
            return c_prob if not hard else (c_prob >= 0.5).long()
        elif self.model_name.lower() == "scbm":
            c_mcmc_prob, c_mcmc_logit, c_triang_cov, y_pred_logits, c_mcmc = self.model(x, validation=True)
            return c_mcmc_prob.mean(dim=-1) if not hard else (c_mcmc.mean(dim=-1) >= 0.5).long()  # [B, C]
        elif self.model_name.lower() == "ar_cbm":
            output = self.model(x, validation=True)
            c_prob = output["c_prob"]
            c = output["head_input"]
            return c_prob.mean(dim=-1) if not hard else (c.mean(dim=-1) >= 0.5).long()  # [B, C]
        elif self.model_name.lower() == "cem":
            return self.model(x, validation=True)["c_prob"]
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

    def extract_logits(self, x, hard):
        if self.model_name.lower() == "vanilla_cbm":
            return self.model(x, validation=True)["c_logit"]
        elif self.model_name.lower() == "mcbm":
            return self.model(x, validation=True)["c_logit"]
        elif self.model_name.lower() == "scbm":
            c_mcmc_prob, c_mcmc_logit, c_triang_cov, y_pred_logits, c_mcmc = self.model(x, validation=True)
            return c_mcmc_logit.mean(dim=-1)
        elif self.model_name.lower() == "ar_cbm":
            output = self.model(x, validation=True)
            c_logit = output["c_logit"]
            return c_logit.mean(dim=-1)  # [B, C]
        elif self.model_name.lower() == "cem":
            return self.model(x, validation=True)["c_logit"]
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

    def extract(self, x, hard=False):
        if self.target == "probs":
            return self.extract_probs(x, hard)
        elif self.target == "logits":
            return self.extract_logits(x, hard)
