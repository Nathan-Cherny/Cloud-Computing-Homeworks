import networkx as nx
import matplotlib.pyplot as plt
import math


def PageRank(pages, d):
    debug = False # useful to make sure my math is right here
    
    for i in pages.values(): print(i)
    print("\n")
    
    converge_limit = 0 # uh converge limit, yeah
    
    # this will just get the forward links for each page
    outgoing = {}
    for page in pages.values():
        for link in page.backlinks:
            if link not in outgoing:
                outgoing[link] = [page]
            else:
                outgoing[link].append(page)
                
    # we have everything we need, PageRank algorithm time
    
    i = 1
    # until the loop breaks...
    while True:
        print(f"————————————————————— Round {i} —————————————————————")
        # for every page...
        for page in pages.values():
            # have a running sum
            value = 0
            # go through each backlink...
            for backlink in page.backlinks:
                if debug: print(backlink.ID, backlink.before_value, "/", len(outgoing[backlink]))
                
                # get the value (all the PR(X)/HOW MANY THEY GO TO) all summed up
                value +=  (backlink.before_value / len(outgoing[backlink]))
                
            if debug: print(f"{1-d} + ({d} * {value})\n")
            
            # then factor in the damp part
            value = (1 - d) + (d * value)
            
            # that's your value!
            page.value = value
            
            print(page.ID, value)
        
        # sum up all the differences, get a total difference from value before round to value now
        # along the way set the before_value (value used for calculations next time) to value 
        difference = 0
        for page in pages.values():
            difference += round(abs(page.before_value - page.value), 2)
            page.before_value = page.value
        
        # if the difference is less than the converge_limit, we've converged, break the loop
        if int(difference) <= converge_limit:
            break
        
        i += 1
    
    print(f"————————————————————— Converged —————————————————————")
    # print(f"\n\nPageRank Converged, Final Value\n")
    for page in pages.values():
        print(page.ID, page.value)
        
    print()
     
# Page class, for organization
class Page:
    pages = {}
    def __init__(self, before_value, ID):
        self.backlinks = []
        self.before_value = before_value
        self.value = before_value
        self.ID = ID
    
    # can't do backlinks until all the other pages are initalized so i made a method to make it easier
    def setBacklinks(self, backlinks):
        for ID in backlinks:
            self.backlinks.append(Page.pages[ID])
    
    # makes pages, yes
    @staticmethod
    def makePages(n_pages, before_value):
        pages = {}
        for i in range(n_pages):
            ID = chr(65 + i)
            pages[ID] = (Page(before_value, ID))
            
        return pages
    
    def __str__(self):
        return f"Page {self.ID} | Value: {self.value} | Before Value: {self.before_value} | Backlinks: {self.backlinks}"
    
    def __repr__(self):
        return f"{self.ID}"
    

# ChatGPT helped out with this function only, just nice for seeing what's going on when debugging
def visualizePageRank(pages):
    
    pages = {key: value.backlinks for key, value in pages.items()}

    # Create directed graph
    G = nx.DiGraph()

    # Add edges (backlink -> page)
    for page, backlinks in pages.items():
        for source in backlinks:
            G.add_edge(source.ID, page)

    # Draw graph
    pos = nx.spring_layout(G)  # layout algorithm

    nx.draw(
        G, pos,
        with_labels=True,
        node_size=500,
        node_color="lightblue",
        font_size=12,
        arrows=True,
        connectionstyle="arc3,rad=0.1"
    )

    plt.title("Page Backlink Graph")
    plt.show()  

def main():
    Page.pages = Page.makePages(3, 1)
    
    Page.pages["A"].setBacklinks(["C", "B"])
    Page.pages["B"].setBacklinks(["A"])
    Page.pages["C"].setBacklinks(["A"])

    # visualizePageRank(Page.pages)
    
    PageRank(Page.pages, 0.85)   
    
    
main()
    