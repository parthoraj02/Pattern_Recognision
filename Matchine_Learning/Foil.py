import math
from typing import List, Tuple, Set, Dict
from dataclasses import dataclass
from copy import deepcopy


@dataclass
class Literal:
    """Represents a literal in a rule (e.g., parent(X, Y))"""
    predicate: str
    args: Tuple[str, ...]

    def __str__(self):
        return f"{self.predicate}({', '.join(self.args)})"

    def __hash__(self):
        return hash((self.predicate, self.args))

    def __eq__(self, other):
        return self.predicate == other.predicate and self.args == other.args


@dataclass
class Rule:
    """Represents a Horn clause rule"""
    head: Literal
    body: List[Literal]

    def __str__(self):
        if not self.body:
            return str(self.head)
        body_str = ", ".join(str(lit) for lit in self.body)
        return f"{self.head} :- {body_str}"

    def get_variables(self) -> Set[str]:
        """Get all variables in the rule"""
        vars = set()
        for arg in self.head.args:
            if arg[0].isupper():
                vars.add(arg)
        for lit in self.body:
            for arg in lit.args:
                if arg[0].isupper():
                    vars.add(arg)
        return vars


class FOIL:
    """First-Order Inductive Learner"""

    def __init__(self, target_predicate: str, arity: int):
        self.target_predicate = target_predicate
        self.arity = arity
        self.rules = []
        self.background_predicates = {}  # predicate_name -> list of tuples

    def add_background_knowledge(self, predicate: str, facts: List[Tuple]):
        """Add background knowledge (known facts)"""
        self.background_predicates[predicate] = facts

    def learn(self, positive_examples: List[Tuple], negative_examples: List[Tuple]) -> List[Rule]:
        """Learn rules from positive and negative examples"""
        uncovered_pos = set(positive_examples)
        learned_rules = []

        while uncovered_pos:
            # Learn a new rule
            rule = self._learn_rule(uncovered_pos, set(negative_examples))
            learned_rules.append(rule)

            # Remove covered positive examples
            covered = self._get_covered_examples(rule, positive_examples)
            uncovered_pos -= covered

            print(f"Learned rule: {rule}")
            print(f"Covered {len(covered)} positive examples")
            print(f"Remaining uncovered: {len(uncovered_pos)}\n")

        self.rules = learned_rules
        return learned_rules

    def _learn_rule(self, pos_examples: Set[Tuple], neg_examples: Set[Tuple]) -> Rule:
        """Learn a single rule"""
        # Initialize rule with head only
        vars = [chr(ord('A') + i) for i in range(self.arity)]
        head = Literal(self.target_predicate, tuple(vars))
        rule = Rule(head, [])

        # Start with all positive examples as candidates
        current_pos = pos_examples.copy()
        current_neg = neg_examples.copy()

        # Specialize rule until no negative examples are covered
        while current_neg:
            best_literal = None
            best_gain = -float('inf')
            best_new_pos = None
            best_new_neg = None

            # Try all possible literals
            candidates = self._generate_candidate_literals(rule)

            for candidate in candidates:
                new_pos, new_neg = self._evaluate_literal(
                    rule, candidate, current_pos, current_neg
                )

                if not new_pos:  # Skip if no positive examples covered
                    continue

                gain = self._foil_gain(
                    len(current_pos), len(current_neg),
                    len(new_pos), len(new_neg),
                    len(new_pos)
                )

                if gain > best_gain:
                    best_gain = gain
                    best_literal = candidate
                    best_new_pos = new_pos
                    best_new_neg = new_neg

            if best_literal is None:
                break

            # Add best literal to rule
            rule.body.append(best_literal)
            current_pos = best_new_pos
            current_neg = best_new_neg

        return rule

    def _generate_candidate_literals(self, rule: Rule) -> List[Literal]:
        """Generate candidate literals to add to rule"""
        candidates = []
        existing_vars = list(rule.get_variables())

        # For each background predicate
        for pred_name, facts in self.background_predicates.items():
            if not facts:
                continue

            pred_arity = len(facts[0])

            # Generate literals with different variable combinations
            # Using existing variables
            self._generate_literals_with_vars(
                pred_name, pred_arity, existing_vars, candidates
            )

            # Introduce one new variable
            if len(existing_vars) < 10:  # Limit total variables
                new_var = chr(ord('A') + len(existing_vars))
                vars_with_new = existing_vars + [new_var]
                self._generate_literals_with_vars(
                    pred_name, pred_arity, vars_with_new, candidates
                )

        return candidates

    def _generate_literals_with_vars(self, pred_name: str, arity: int,
                                     available_vars: List[str], candidates: List[Literal]):
        """Generate literals using available variables"""
        # Generate a subset of possible combinations to avoid explosion
        if arity == 1:
            for v in available_vars:
                candidates.append(Literal(pred_name, (v,)))
        elif arity == 2:
            for v1 in available_vars:
                for v2 in available_vars:
                    candidates.append(Literal(pred_name, (v1, v2)))

    def _evaluate_literal(self, rule: Rule, literal: Literal,
                          pos_examples: Set[Tuple], neg_examples: Set[Tuple]) -> Tuple[Set[Tuple], Set[Tuple]]:
        """Evaluate how many examples are covered when adding a literal"""
        new_rule = Rule(rule.head, rule.body + [literal])

        new_pos = set()
        for ex in pos_examples:
            if self._covers_example(new_rule, ex):
                new_pos.add(ex)

        new_neg = set()
        for ex in neg_examples:
            if self._covers_example(new_rule, ex):
                new_neg.add(ex)

        return new_pos, new_neg

    def _covers_example(self, rule: Rule, example: Tuple) -> bool:
        """Check if a rule covers an example"""
        # Create initial binding from head to example
        binding = {}
        for i, (var, val) in enumerate(zip(rule.head.args, example)):
            binding[var] = val

        # Try to satisfy all body literals
        return self._satisfy_body(rule.body, binding, 0)

    def _satisfy_body(self, body: List[Literal], binding: Dict[str, str], idx: int) -> bool:
        """Recursively satisfy body literals with backtracking"""
        if idx >= len(body):
            return True

        literal = body[idx]
        pred_facts = self.background_predicates.get(literal.predicate, [])

        # Try each fact
        for fact in pred_facts:
            new_binding = binding.copy()
            match = True

            # Try to match literal arguments with fact
            for arg, val in zip(literal.args, fact):
                if arg in new_binding:
                    if new_binding[arg] != val:
                        match = False
                        break
                else:
                    new_binding[arg] = val

            if match and self._satisfy_body(body, new_binding, idx + 1):
                return True

        return False

    def _get_covered_examples(self, rule: Rule, examples: List[Tuple]) -> Set[Tuple]:
        """Get examples covered by a rule"""
        covered = set()
        for ex in examples:
            if self._covers_example(rule, ex):
                covered.add(ex)
        return covered

    def _foil_gain(self, p0: int, n0: int, p1: int, n1: int, t: int) -> float:
        """Calculate FOIL gain"""
        if p0 == 0 or p1 == 0:
            return 0

        if p0 + n0 == 0 or p1 + n1 == 0:
            return 0

        log_before = math.log2(p0 / (p0 + n0)) if p0 + n0 > 0 else 0
        log_after = math.log2(p1 / (p1 + n1)) if p1 + n1 > 0 else 0

        return t * (log_after - log_before)


# Example usage
if __name__ == "__main__":
    # Create FOIL learner for grandparent relation
    foil = FOIL("grandparent", 2)

    # Add background knowledge
    parent_facts = [
        ("tom", "bob"),
        ("tom", "liz"),
        ("bob", "ann"),
        ("bob", "pat"),
        ("pat", "jim")
    ]
    foil.add_background_knowledge("parent", parent_facts)

    # Positive examples: grandparent relationships
    positive = [
        ("tom", "ann"),
        ("tom", "pat"),
        ("bob", "jim")
    ]

    # Negative examples: not grandparent relationships
    negative = [
        ("tom", "bob"),  # parent, not grandparent
        ("ann", "tom"),  # wrong direction
        ("bob", "liz"),  # siblings
        ("jim", "pat"),  # wrong direction
    ]

    print("Learning grandparent rules...\n")
    rules = foil.learn(positive, negative)

    print("\n=== Final Learned Rules ===")
    for i, rule in enumerate(rules, 1):
        print(f"{i}. {rule}")