class Node:
    def __init__(self, attribute=None, label=None, children=None):
        self.attribute   = attribute      # attribute used for split
        self.label       = label          # class label if leaf
        self.children    = children or {}
        self.class_counts = {}            # {class_label: count} at this node
    
    def majority_class(self):
        """Return the class with the highest count stored in this node."""
        if not self.class_counts:
            return self.label          # leaf with no counts recorded
        return max(self.class_counts, key=self.class_counts.get)


tree = Node(
    attribute="Outlook",
    children={
        "Sunny": Node(
            attribute="Humidity",
            children={
                "High": Node(label="No"),
                "Normal": Node(label="Yes")
            }
        ),
        "Rain": Node(label="Yes"),
        "Overcast": Node(label="Yes")
    }
)