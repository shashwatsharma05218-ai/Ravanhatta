#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <cmath>
#include <vector>

namespace
{
constexpr float twoPi = 6.283185307f;

struct SVF   // state variable filter (TPT)
{
    float g = 0, k = 1, s1 = 0, s2 = 0, bp = 0, lp = 0;
    void set (float hz, float q, float sr)
    {
        g = std::tan (0.5f * twoPi * juce::jmin (hz, sr * 0.45f) / sr);
        k = 1.0f / q;
    }
    void process (float x)
    {
        bp = (g * (x - s2) + s1) / (1.0f + g * (g + k));
        lp = s2 + g * bp;
        s1 = 2.0f * bp - s1;
        s2 = 2.0f * lp - s2;
    }
    void reset() { s1 = s2 = bp = lp = 0; }
};

struct Sympathetic   // a tuned, damped delay line
{
    std::vector<float> data;
    int write = 0;
    float delay = 100, damp = 0;
    void prepare (float sr) { data.assign ((size_t) (sr / 40.0f) + 4, 0.0f); write = 0; damp = 0; }
    void tune (float hz, float sr) { delay = sr / hz - 0.5f; }
    float process (float x)
    {
        const int size = (int) data.size();
        float read = (float) write - delay;
        if (read < 0) read += (float) size;
        const int i = (int) read;
        const float frac = read - (float) i;
        const float y = data[(size_t) (i % size)] * (1.0f - frac) + data[(size_t) ((i + 1) % size)] * frac;
        damp += 0.6f * (y - damp);
        data[(size_t) write] = x + damp * 0.996f;
        write = (write + 1) % size;
        return y;
    }
};

// sawtooth (the shape of a bowed string) with polyBLEP anti-aliasing
float saw (float& phase, float inc)
{
    phase += inc;
    if (phase >= 1.0f) phase -= 1.0f;
    float s = 2.0f * phase - 1.0f;
    if (phase < inc)        { const float t = phase / inc;          s -= t + t - t * t - 1.0f; }
    if (phase > 1.0f - inc) { const float t = (phase - 1.0f) / inc; s -= t * t + t + t + 1.0f; }
    return s;
}
}

class Ravanhatta : public juce::AudioProcessor
{
public:
    Ravanhatta() : AudioProcessor (BusesProperties().withOutput ("Out", juce::AudioChannelSet::stereo(), true)),
                   params (*this, nullptr, "params", layout()) {}

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        auto add = [&l] (const char* id, const char* name, float lo, float hi, float def)
        {
            l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name,
                   juce::NormalisableRange<float> (lo, hi), def));
        };
        l.add (std::make_unique<juce::AudioParameterChoice> (juce::ParameterID { "sa", 1 }, "Sa (sympathetic tuning)",
               juce::StringArray { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" }, 2));
        add ("meend",  "Meend / Slide (s)",      0.01f, 0.8f,   0.16f);
        add ("gdepth", "Gamak Depth (cents)",    0.0f,  150.0f, 40.0f);
        add ("grate",  "Gamak Rate (Hz)",        3.0f,  9.0f,   5.8f);
        add ("bright", "Bow Pressure",           0.0f,  1.0f,   0.55f);
        add ("noise",  "Horsehair Noise",        0.0f,  1.0f,   0.4f);
        add ("body",   "Coconut Body",           0.0f,  1.0f,   0.7f);
        add ("symp",   "Sympathetic Strings",    0.0f,  1.0f,   0.45f);
        add ("bells",  "Bow Ghungroo",           0.0f,  1.0f,   0.25f);
        add ("attack", "Bow Attack (s)",         0.01f, 0.5f,   0.07f);
        add ("release","Release (s)",            0.05f, 2.0f,   0.3f);
        add ("bend",   "Wheel Range (semi)",     1.0f,  12.0f,  2.0f);
        add ("reverb", "Room",                   0.0f,  1.0f,   0.25f);
        add ("gain",   "Volume",                 0.0f,  1.0f,   0.7f);
        return l;
    }

    float get (const char* id) const { return params.getRawParameterValue (id)->load(); }

    void prepareToPlay (double rate, int) override
    {
        sr = (float) rate;
        reverb.setSampleRate (rate);
        reverb.reset();
        for (auto& s : strings) s.prepare (sr);
        for (auto& f : body) f.reset();
        for (auto& f : bell) f.reset();
        tone.reset();
        held.ensureStorageAllocated (128);
        held.clearQuick();
        env = jingle = 0;
    }
    void releaseResources() override {}

    void slideTo (int note)
    {
        from = pitch;
        target = (float) note;
        progress = 0;
    }

    void handle (const juce::MidiMessage& m)
    {
        if (m.isNoteOn())
        {
            const bool silent = held.isEmpty() && env < 0.001f;
            held.removeFirstMatchingValue (m.getNoteNumber());
            held.add (m.getNoteNumber());
            velocity = m.getFloatVelocity();
            if (silent) { pitch = (float) m.getNoteNumber() - 0.7f; age = 0; }
            slideTo (m.getNoteNumber());
            jingle = 1.0f;                       // each stroke shakes the bells
        }
        else if (m.isNoteOff())
        {
            const bool wasTop = ! held.isEmpty() && held.getLast() == m.getNoteNumber();
            held.removeFirstMatchingValue (m.getNoteNumber());
            if (wasTop && ! held.isEmpty()) slideTo (held.getLast());
        }
        else if (m.isPitchWheel())          wheel = (float) (m.getPitchWheelValue() - 8192) / 8192.0f;
        else if (m.isControllerOfType (1))  mod = (float) m.getControllerValue() / 127.0f;
        else if (m.isAllNotesOff() || m.isAllSoundOff()) held.clearQuick();
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override
    {
        juce::ScopedNoDenormals noDenormals;
        buffer.clear();
        keyState.processNextMidiBuffer (midi, 0, buffer.getNumSamples(), true);

        const int scale[] = { 0, 2, 4, 5, 7, 9, 11, 12 };
        const int sa = 60 + (int) get ("sa");
        for (size_t n = 0; n < strings.size(); ++n)
            strings[n].tune (440.0f * std::exp2 ((float) (sa + scale[n] - 69) / 12.0f), sr);

        int pos = 0;
        for (const auto meta : midi)
        {
            render (buffer, pos, meta.samplePosition);
            pos = meta.samplePosition;
            handle (meta.getMessage());
        }
        render (buffer, pos, buffer.getNumSamples());

        juce::Reverb::Parameters r;
        r.roomSize = 0.55f;
        r.wetLevel = get ("reverb") * 0.45f;
        r.dryLevel = 0.8f;
        reverb.setParameters (r);
        reverb.processStereo (buffer.getWritePointer (0), buffer.getWritePointer (1), buffer.getNumSamples());
    }

    void render (juce::AudioBuffer<float>& buffer, int start, int end)
    {
        if (end <= start) return;
        const float dt = 1.0f / sr;
        const float meend = get ("meend"), gdepth = get ("gdepth") + 60.0f * mod, grate = get ("grate");
        const float bright = get ("bright"), noiseAmt = get ("noise"), bodyAmt = get ("body");
        const float symp = get ("symp"), bells = get ("bells"), gain = get ("gain");
        const float up = 1.0f - std::exp (-dt * 4.0f / get ("attack"));
        const float down = 1.0f - std::exp (-dt * 5.0f / get ("release"));
        const float jingleDecay = std::exp (-dt / 0.09f);
        const float bendSemis = wheel * get ("bend");

        body[0].set (480.0f, 4.0f, sr);
        body[1].set (1150.0f, 5.0f, sr);
        body[2].set (2600.0f, 3.0f, sr);
        bell[0].set (4200.0f, 25.0f, sr);
        bell[1].set (6300.0f, 30.0f, sr);

        for (int i = start; i < end; ++i)
        {
            const bool gate = ! held.isEmpty();
            env += ((gate ? 0.45f + 0.55f * velocity : 0.0f) - env) * (gate ? up : down);

            // meend: smooth S-shaped slide from the old pitch to the new one
            progress = juce::jmin (1.0f, progress + dt / meend);
            pitch = from + (target - from) * progress * progress * (3.0f - 2.0f * progress);

            age += dt;
            gPhase += grate * dt;
            gPhase -= std::floor (gPhase);
            const float fade = juce::jlimit (0.0f, 1.0f, (age - 0.2f) / 0.5f);
            wander += (random.nextFloat() * 2.0f - 1.0f - wander) * 8.0f * dt;
            const float cents = gdepth * fade * std::sin (twoPi * gPhase) + 20.0f * wander;
            const float hz = 440.0f * std::exp2 ((pitch + bendSemis + cents / 100.0f - 69.0f) / 12.0f);

            const float noise = random.nextFloat() * 2.0f - 1.0f;
            float string = 0.8f * saw (phase1, hz * dt) + 0.2f * saw (phase2, hz * 1.004f * dt);
            string += noiseAmt * noise * (0.15f + 0.25f * (1.0f - phase1));   // bow scrape
            tone.set (900.0f + 7000.0f * bright * env, 0.8f, sr);
            tone.process (string * env);
            const float dry = tone.lp;

            float shell = 0;
            for (auto& f : body) { f.process (dry); shell += f.bp * f.k; }
            float out = dry * (1.0f - 0.7f * bodyAmt) + shell * 2.0f * bodyAmt;

            float ring = 0;
            for (auto& s : strings) ring += s.process (out * 0.006f);
            out += ring * symp;

            // ghungroo: short random bursts into two high resonators
            const float hit = random.nextFloat() < 250.0f * dt ? noise * jingle * 6.0f : 0.0f;
            jingle *= jingleDecay;
            float metal = 0;
            for (auto& f : bell) { f.process (hit); metal += f.bp * f.k; }
            out += metal * bells * 3.0f;

            const float y = std::tanh (out * 0.6f) * gain;
            buffer.setSample (0, i, y);
            buffer.setSample (1, i, y);
        }
    }

    bool isBusesLayoutSupported (const BusesLayout& b) const override { return b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo(); }
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Ravanhatta"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 4.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock& data) override
    {
        if (auto xml = params.copyState().createXml()) copyXmlToBinary (*xml, data);
    }
    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size)) params.replaceState (juce::ValueTree::fromXml (*xml));
    }

    juce::MidiKeyboardState keyState;

private:
    juce::AudioProcessorValueTreeState params;
    juce::Array<int> held;
    juce::Random random;
    juce::Reverb reverb;
    std::array<Sympathetic, 8> strings;
    std::array<SVF, 3> body;
    std::array<SVF, 2> bell;
    SVF tone;
    float sr = 44100, env = 0, velocity = 0, pitch = 62, from = 62, target = 62, progress = 1;
    float age = 0, gPhase = 0, wander = 0, phase1 = 0, phase2 = 0, jingle = 0, wheel = 0, mod = 0;
};

class Editor : public juce::AudioProcessorEditor
{
public:
    explicit Editor (Ravanhatta& p) : AudioProcessorEditor (p), controls (p),
        keys (p.keyState, juce::MidiKeyboardComponent::horizontalKeyboard)
    {
        addAndMakeVisible (controls);
        addAndMakeVisible (keys);
        setSize (640, 560);
    }
    void resized() override
    {
        auto area = getLocalBounds();
        keys.setBounds (area.removeFromBottom (100));
        controls.setBounds (area);
    }
private:
    juce::GenericAudioProcessorEditor controls;
    juce::MidiKeyboardComponent keys;
};

juce::AudioProcessorEditor* Ravanhatta::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Ravanhatta(); }
