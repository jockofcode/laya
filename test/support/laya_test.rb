# Where the tests find the checkpoint: $LAYA_MODEL, else models/laya-multilingual
# (fetch it with bin/fetch_model.sh).
module LayaTest
  def self.model_dir
    env = ENV["LAYA_MODEL"]
    return env unless env.nil? || env.empty?
    File.expand_path("../../models/laya-multilingual", __dir__)
  end
end
