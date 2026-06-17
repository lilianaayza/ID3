from node import Node
import numpy as np
from gain import gain


class ID3:
    def __init__(self):
        self.tree = None

    def train(self, data, target=None):
        self.tree = Node()
        self._build_tree(data, node=self.tree, target=target)

    def _build_tree(self, data, node, target=None):
        # Determine which column is the class label
        class_name = target if target else data.columns[-1]
        labels = np.unique(data[class_name])

        # Record count of classes 
        node.class_counts = {lbl: int((data[class_name] == lbl).sum())
                         for lbl in labels}

        # Base case 1: all examples have the same class label
        if len(labels) == 1:
            node.label = labels[0]        
            return

        # Base case 2: no attributes left to split on
        if len(data.columns) == 1:
            counts = np.zeros(len(labels), dtype=int)
            for i in range(len(labels)):
                counts[i] = sum(data[class_name] == labels[i])
            max_index = np.argmax(counts)
            node.label = labels[max_index]
            return

        # Recursive case: find the best attribute by information gain
        feature_cols = [c for c in data.columns if c != class_name]
        gains = np.zeros(len(feature_cols))
        for i, col in enumerate(feature_cols):
            gains[i] = gain(data, col, class_name)  

        best_attr = feature_cols[np.argmax(gains)]
        node.attribute = best_attr

        # Split on each unique value of the best attribute
        for val in np.unique(data[best_attr]):
            subset = data[data[best_attr] == val].drop(columns=[best_attr]) 
            child = Node()
            node.children[val] = child

            if subset.empty:
                # Assign majority label from parent data when subset is empty
                counts = np.array([sum(data[class_name] == lbl) for lbl in labels])
                child.label = labels[np.argmax(counts)]
            else:
                self._build_tree(data=subset, node=child, target=class_name)

    def visualize(self, node=None, prefix="", is_last=True):
        if self.tree is None:
            print("Tree has not been trained yet.")
            return

        node = node or self.tree
        connector = "└── " if is_last else "├── "
        child_prefix = prefix + ("    " if is_last else "│   ")

        if node.label is not None:
            print(f"{prefix}{connector}LEAF: {node.label}")
            return

        print(f"{prefix}{connector}[{node.attribute}]")

        children = list(node.children.items())
        for i, (val, child) in enumerate(children):
            print(f"{child_prefix}{'└── ' if i == len(children)-1 else '├── '}{val}")
            self.visualize(child, child_prefix + ("    " if i == len(children)-1 else "│   "), i == len(children)-1)

    def predict(self, sample):
        node = self.tree
        while node.label is None:
            val = sample[node.attribute]
            if val not in node.children:
                return node.majority_class()   # ← was: return None
            node = node.children[val]
        return node.label


