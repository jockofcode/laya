# Measure the built scanner on labeled lines (CRuby, development only).
#
#   ruby eval/score.rb [LABELED.tsv...] [-- SCANNER OPTIONS]
#   ruby eval/score.rb eval/holdout.tsv -- -t 0.6 -b accelerate
#
# Each .tsv line is "1<TAB>line" for a secret or "0<TAB>line" for a clean
# line. The default is both eval/tuning.tsv and eval/holdout.tsv. The lines
# are written to a temporary file without their labels, build/bin/secret_scan
# runs once on each set, and its output is compared with the labels.
require "tempfile"

here = File.expand_path("..", __dir__)
scanner = File.join(here, "build", "bin", "secret_scan")
abort "score.rb: build the scanner first (spin build in #{here})" unless File.executable?(scanner)

sep = ARGV.index("--")
sets = sep ? ARGV[0...sep] : ARGV
opts = sep ? ARGV[(sep + 1)..] : []
sets = %w[tuning.tsv holdout.tsv].map { |f| File.join(__dir__, f) } if sets.empty?

sets.each do |set|
  rows = File.readlines(set, chomp: true).reject(&:empty?).map do |l|
    label, line = l.split("\t", 2)
    [label == "1", line]
  end
  flagged = {}
  Tempfile.create(["secret_scan", ".txt"]) do |f|
    rows.each { |_, line| f.puts line }
    f.flush
    out = IO.popen([scanner, "-v", *opts, f.path], &:read)
    out.each_line do |o|
      next unless o.start_with?(f.path + ":")
      rest = o[(f.path.size + 1)..]
      n = rest.to_i
      flagged[n] = rest[/\[([^\]]*)\]/, 1] if n > 0
    end
  end
  pos = rows.count(&:first)
  tp = fp = 0
  errors = []
  rows.each_with_index do |(secret, line), i|
    why = flagged[i + 1]
    if secret && why then tp += 1
    elsif !secret && why then fp += 1; errors << "  false alarm [#{why}]  #{line}"
    elsif secret then errors << "  missed              #{line}"
    end
  end
  puts "#{File.basename(set)}: caught #{tp}/#{pos} secrets, #{fp}/#{rows.size - pos} false alarms"
  errors.each { |e| puts e }
end
