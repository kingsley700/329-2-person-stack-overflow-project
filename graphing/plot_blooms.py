# TODO(Vassilios): the edges are ready in graphing/data/prepped_data_blooms/bloom_edges.csv
# (source, target, bloom_level, bloom_name, weight; one row per user pair per level, level 0 = Unclassified).
# Run setup/preproc.py then graphing/prep_blooms.py to regenerate it.

#The Bloom's level will then be incorporated into 
#the edges of the graph, and you will want a separate
#edge for each level of the Bloom's taxonomy. For 
#example, user A answers 10 questions from user B.
#In the original graph, there is 1 edge between 
#A and B that is 10 "units" thick. Let's say 3 of
#these questions are Remembering, 2 are Analyzing,
#and 5 are Evaluating. Then in the Bloom's version
#of the graph, there are 3 edges between A and B 
#corresponding to the 3 types of questions with 
#appropriate thicknesses representing the frequency
#of each question type. If it gets too cluttered,
#you may choose to draw them as separate graphs 
#so you have an original, full picture graph,
#then a separate graph for each of the Bloom's levels.