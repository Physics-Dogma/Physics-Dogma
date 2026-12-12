// One row per accepted spring, in the stable order of the feature-key map.
// Store row-major frames regardless of Eigen's native column-major layout.
VecX Engine::archive_springs() const {
    constexpr int width=20;
    VecX records(width*penalty_history.size());
    Eigen::Index offset=0;
    for(const auto& entry:penalty_history) {
        const auto& key=entry.first;
        const auto& state=entry.second;
        for(int j=0;j<4;++j) records[offset+j]=key[j];
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j) records[offset+4+3*i+j]=state.surface_frame(i,j);
        records.segment<3>(offset+13)=state.normal;
        records.segment<3>(offset+16)=state.extension;
        records[offset+19]=state.load;
        offset+=width;
    }
    return records;
}

void Engine::restore_springs(const double* records,size_t count) {
    constexpr size_t width=20;
    if(count%width) throw std::invalid_argument("invalid contact-history record length");
    std::map<PenaltyID,PenaltyHistory> restored;
    for(size_t offset=0;offset<count;offset+=width) {
        PenaltyID key;
        PenaltyHistory state;
        const double* row=records+offset;
        for(int j=0;j<4;++j) {
            if(!std::isfinite(row[j]) || row[j]<-1 || row[j]>std::numeric_limits<int>::max() || row[j]!=std::trunc(row[j]))
                throw std::invalid_argument("invalid contact feature index");
            key[j]=static_cast<int>(row[j]);
        }
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j) state.surface_frame(i,j)=row[4+3*i+j];
        state.normal=Eigen::Map<const Vec3>(row+13);
        state.extension=Eigen::Map<const Vec3>(row+16);
        state.load=row[19];
        if(!state.surface_frame.allFinite() || !state.normal.allFinite() ||
           !state.extension.allFinite() || !std::isfinite(state.load) || state.load<0.)
            throw std::invalid_argument("invalid contact spring state");
        if(!restored.emplace(key,state).second)
            throw std::invalid_argument("duplicate contact spring key");
    }
    penalty_history.swap(restored);
    penalty_candidate.clear();
    penalty_limits.clear();
}
