from opendock.scorer.scoring_function import BaseScoringFunction


class HybridSF(BaseScoringFunction):
    def __init__(self, receptor, ligand, **kwargs):
        super(HybridSF, self).__init__(receptor, ligand)

        self.scorers_ = kwargs.pop("scorers", [])
        self.weights_ = kwargs.pop("weights", [])

        self.scorings_ = {}
        self.score_ = None

        assert len(self.scorers_) == len(self.weights_)

    def scoring(self):
        self.score_ = None
        for i in range(len(self.scorers_)):
            _score = self.scorers_[i].scoring().reshape((1, -1))
            if self.score_ is None:
                self.score_ = _score * self.weights_[i]
            else:
                self.score_ += _score * self.weights_[i]

            self.scorings_[self.scorers_[i].__class__.__name__] = _score.detach().numpy().ravel()[0]

        self.scorings_["hybrid"] = self.score_.detach().numpy().ravel()[0]

        return self.score_.reshape((1, 1))
