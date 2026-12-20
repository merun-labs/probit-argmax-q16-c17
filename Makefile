CC ?= gcc
CFLAGS_TU = -O2 -std=c17 -Wall -Wextra -Werror
CFLAGS_BENCH = -O2 -std=c17 -Wall -Wextra -Werror -ffp-contract=off
LDFLAGS = -lm

all: probit_bench

probit_q16_tu.o: probit_q16_tu.c probit_q16.h probit_q16_lut.h
	$(CC) $(CFLAGS_TU) -c probit_q16_tu.c -o probit_q16_tu.o

probit_bench.o: probit_bench.c probit_q16.h
	$(CC) $(CFLAGS_BENCH) -c probit_bench.c -o probit_bench.o

probit_bench: probit_q16_tu.o probit_bench.o
	$(CC) probit_q16_tu.o probit_bench.o $(LDFLAGS) -o probit_bench

run: probit_bench
	./probit_bench

clean:
	rm -f probit_q16_tu.o probit_bench.o probit_bench

.PHONY: all run clean
