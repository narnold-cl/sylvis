# Plot recipes. Edit the commented lines to add variants; `make help` for syntax.
PY      ?= python3
SOURCE  ?= lexique          # lexique | wikipron | rhapsodie
OUT     ?= plots
ARGS    ?=                  # extra options for every command, e.g. ARGS="--png --band 1"
SAMPLE  ?=                  # SAMPLE=1 uses data/sample/
SRC     := $(strip $(SOURCE))
FLAGS   := --source $(SRC) $(if $(SAMPLE),--sample) $(ARGS)
RUN     := $(PY) -m sylviz
PLOT     = $(RUN) $(1) $(FLAGS) --out $(OUT)
PREF_OUT ?= $(OUT)/.preferred
PREFERRED_PLOT = $(RUN) $(1) $(FLAGS) --out $(PREF_OUT)
# only Lexique has frequency weights; elsewhere tokens stand in for them
FREQ    := $(if $(filter lexique,$(SRC)),form,tokens)

.PHONY: help load preferred margins positions nasals adjacency dependency sonority compare \
        all sample all-sources test clean clean-cache fetch-rhapsodie-sample fetch-wikipron

help:
	@echo 'make load        parse + cache + filter report (log: logs/rejected_SOURCE.tsv)'
	@echo 'make preferred   recommended figures + symlinks in OUT/pref/'
	@echo 'make all         every plot family         make all-sources  for all three backends'
	@echo 'make margins | positions | nasals | adjacency | dependency | sonority | compare'
	@echo 'make sample      all, on the tiny sample data'
	@echo 'make test | clean | clean-cache | fetch-rhapsodie-sample | fetch-wikipron'
	@echo 'Variables: SOURCE=$(SRC) OUT=$(OUT) SAMPLE=1 ARGS="..."'
	@echo
	@echo 'Files: OUT/SOURCE/PLOT/PLOT__SOURCE__key-value_key-value...[__panel-M][__notitle].png|svg'
	@echo '  keys = the options below (maxsyl sv bylen min mmerge nmerge classbg minline)'
	@echo '  __panel-M   one measure of a combined figure (always untitled)'
	@echo '  __notitle   no title; title, description and parameters are in the .meta file'
	@echo
	@$(RUN) options

load:
	$(RUN) load $(FLAGS)

# ---------------------------------------------------------------- recommended
preferred:
	$(call PREFERRED_PLOT,adjacency) --margin onset coda --order sonority          # * preferred figure
	$(call PREFERRED_PLOT,margins) --sort onset
	$(call PREFERRED_PLOT,margins) --sort onset --by-length no
	$(call PREFERRED_PLOT,positions) --total-share no
	$(call PREFERRED_PLOT,positions) --total-share yes
	$(call PREFERRED_PLOT,nasals)
	@mkdir -p $(OUT)/pref
	@if [ -d "$(PREF_OUT)" ]; then \
		find "$(PREF_OUT)" -type f | while IFS= read -r file; do \
			rel=$${file#$(PREF_OUT)/}; \
			dest="$(OUT)/$$rel"; \
			mkdir -p "$$(dirname "$$dest")"; \
			mv "$$file" "$$dest"; \
			ln -sfn "../$$rel" "$(OUT)/pref/$$(basename "$$file")"; \
		done; \
	fi
	@rm -rf $(PREF_OUT)

# ---------------------------------------------------------------- families
margins:                     # sorted by tokens (config [ref])
	$(call PLOT,margins) --sort onset coda --by-length yes
	$(call PLOT,margins) --sort diff --mirrormerge no yes
	$(call PLOT,margins) --sort onset --by-length no
#	$(call PLOT,margins) --sort onset --ref lemma
#	$(call PLOT,margins) --glides exclude                # compare without glides
#	$(call PLOT,margins) --mirror yes --sort diff

positions:                   # V/Ṽ and glides merged; sorted by types, tokens, frequency
	$(call PLOT,positions) --total-share no
	$(call PLOT,positions) --total-share yes
	$(call PLOT,positions) --scheme word overall                   # all word lengths
	$(call PLOT,positions) --glide-merge no                        # only V/Ṽ merged
	$(call PLOT,positions) --nasal-merge no --glide-merge no       # full structures
	$(call PLOT,positions) --ref types tokens --measures types,tokens  # types vs tokens
#	$(call PLOT,positions) --measures types,form
#	$(call PLOT,positions) --left-labels no              # labels only in the middle
#	$(call PLOT,positions) --min-share 1
#	$(call PLOT,positions) --by-length no

nasals:
	$(call PLOT,nasals)
#	$(call PLOT,nasals) --metric relative

adjacency:
	$(call PLOT,adjacency) --margin onset coda --order sonority --prune none empty    # * preferred
	$(call PLOT,adjacency) --margin onset coda --order sonority --merge yes           # * preferred
	$(call PLOT,adjacency) --margin onset coda --order sonority --class-bg yes        # experimental
	$(call PLOT,adjacency) --margin onset coda --order first second --prune empty
	$(call PLOT,adjacency) --margin onset coda --order sonority --glides exclude --prune empty
#	$(call PLOT,adjacency) --prune sparse --min-line 1
#	$(call PLOT,adjacency) --small hide               # drop cells below 1 per mille
#	$(call PLOT,adjacency) --small label              # write "<1"
#	$(call PLOT,adjacency) --values count
#	$(call PLOT,adjacency) --bigrams exact               # two-member clusters only

dependency:
	$(call PLOT,dependency)
#	$(call PLOT,dependency) --prune sparse --min-share 2

sonority:
	$(call PLOT,sonority) --matrix no
	$(call PLOT,sonority) --matrix yes

# (a) lexicon types, (b1) frequency weighted, (b2) 1st vs 4th decile, (c) spoken
compare:
	$(call PLOT,compare) --unit onset coda syllable
#	$(call PLOT,compare) --series lexique:types lexique:types:d1 lexique:types:d4
#	$(call PLOT,compare) --series lexique:form rhapsodie:tokens wikipron:types

all: margins positions nasals adjacency dependency sonority compare

all-sources:
	#$(MAKE) all SOURCE=lexique
	$(MAKE) margins positions nasals adjacency dependency sonority SOURCE=wikipron
	$(MAKE) margins positions nasals adjacency dependency sonority SOURCE=rhapsodie

sample:
	$(MAKE) all SAMPLE=1 OUT=sample_plots

test:
	$(PY) -m unittest -q

fetch-rhapsodie-sample:      # one annotated sample, as shipped with the SLAM tool
	mkdir -p data/sample/rhapsodie
	curl -fsSL -o data/sample/rhapsodie/Rhap-M2001.TextGrid \
	  https://raw.githubusercontent.com/jbeliao/SLAM/master/data/Rhap-M2001.TextGrid

fetch-wikipron:
	curl -fsSL -o data/fr.tsv \
	  https://raw.githubusercontent.com/CUNY-CL/wikipron/master/data/scrape/tsv/fra_latn_broad.tsv

clean:
	rm -rf $(OUT) sample_plots logs
clean-cache:
	rm -rf .cache
